"""
backend/agents_integration.py — FastAPI <-> n8n multi-agent seam (hardened).

After a session is saved, this fires the session to n8n (send_session_event),
receives the insights callback (POST /api/sessions/{id}/insights), stores them,
serves them to the clinician dashboard, and lets the physio approve/reject the
AI coaching before the patient ever sees it.

Already wired in main.py:
    from agents_integration import router as agents_router, ensure_agent_tables
    app.include_router(agents_router)
    ensure_agent_tables()
And in ai_routes.py finish():
    background_tasks.add_task(send_session_event, saved.id)

Env:
    AGENTS_ENABLED=true|false     turn the feature on/off without code changes
    N8N_WEBHOOK_URL               e.g. http://localhost:5678/webhook/session-completed
    AGENT_KEY                     shared secret, X-Agent-Key header, both directions
"""
import os
import json
import hmac
import time
import logging
import datetime
from typing import Optional

import requests
from fastapi import APIRouter, Depends, HTTPException, Header, Body
from sqlalchemy import (
    Column, Integer, String, Text, Boolean, DateTime, ForeignKey,
)
from sqlalchemy.exc import IntegrityError

from database import get_db, engine, Base, SessionLocal
from models import Session as SessionModel, Rep, Fault, Prescription
from sync import current_patient_id          # reuse the patient-token dependency

log = logging.getLogger("agents")
router = APIRouter(tags=["agents"])

AGENTS_ENABLED = os.getenv("AGENTS_ENABLED", "true").lower() == "true"
N8N_WEBHOOK_URL = os.getenv(
    "N8N_WEBHOOK_URL", "http://localhost:5678/webhook/session-completed"
)
AGENT_KEY = os.getenv("AGENT_KEY", "")
CONTRACT_VERSION = "1.0"


# ---------------------------------------------------------------------------
# Storage: one row of insights per session, in its own table so a late / failed
# / regenerated insight never touches the session record.
# ---------------------------------------------------------------------------
class AgentInsight(Base):
    __tablename__ = "agent_insights"

    id = Column(Integer, primary_key=True)
    session_id = Column(Integer, ForeignKey("sessions.id"), index=True)
    request_id = Column(String(64), unique=True, index=True)
    payload = Column(Text)                     # full insights JSON
    needs_attention = Column(Boolean, default=False)
    coaching_status = Column(String(32), default="pending_review")
    reviewed_by = Column(String(64), nullable=True)
    reviewed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)


def ensure_agent_tables():
    """Dev convenience: create only the agent_insights table."""
    Base.metadata.create_all(bind=engine, tables=[AgentInsight.__table__])


# ---------------------------------------------------------------------------
# Normalizers — bridge the repo's data to the agent contract.
#   quality: scorer emits 0..100, contract wants 0..1
#   faults : rules.py emits English sentences, agents want stable codes
# ---------------------------------------------------------------------------
def normalize_quality(value):
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if 0.0 <= v <= 1.0:
        return round(v, 4)
    if 1.0 < v <= 100.0:
        return round(v / 100.0, 4)
    return None


# order matters: more specific sentences first (they share words)
_FAULT_RULES = [
    (("slow down", "too fast"), "TOO_FAST"),
    (("shoulders level",), "SHOULDER_ASYMMETRY"),
    (("shoulder down", "shrug"), "SHOULDER_HIKE"),
    (("back straight", "leaning"), "TRUNK_LEAN"),
    (("bend your elbow", "incomplete flexion"), "ROM_INCOMPLETE_FLEX"),
    (("raise your arm", "a little higher"), "ROM_INCOMPLETE_RAISE"),
    (("incomplete extension", "straighten your arm"), "ROM_INCOMPLETE_EXTEND"),
    (("lower your arm",), "ROM_INCOMPLETE_LOWER"),
]


def normalize_fault(text):
    if not text:
        return None
    t = str(text).strip().lower()
    if t in ("", "ok"):
        return None
    for needles, code in _FAULT_RULES:
        if any(n in t for n in needles):
            return code
    return "OTHER"


def event_request_id(session):
    """Stable idempotency key for a session event."""
    return session.session_uuid or f"session-{session.id}"


# ---------------------------------------------------------------------------
# Build the session.completed event from DB rows.
# ---------------------------------------------------------------------------
def _prescription_snapshot(db, s):
    try:
        raw = json.loads(s.raw_json) if s.raw_json else {}
    except (ValueError, TypeError):
        raw = {}
    snap = raw.get("prescription")
    if snap:
        return snap
    p = (
        db.query(Prescription)
        .filter(Prescription.patient_id == s.patient_id)
        .order_by(Prescription.id.desc())
        .first()
    )
    if not p:
        return {}
    return {
        "exercise": getattr(p, "exercise", None),
        "target_reps": getattr(p, "target_reps", None),
        "target_rom": getattr(p, "target_rom", None),
        "contract_version": getattr(p, "contract_version", None),
    }


def _fault_counts_for_session(db, session_id):
    counts = {}
    reps = db.query(Rep).filter(Rep.session_id == session_id).all()
    for r in reps:
        for f in db.query(Fault).filter(Fault.rep_id == r.id).all():
            code = normalize_fault(f.fault_text)
            if code:
                counts[code] = counts.get(code, 0) + 1
    return counts


def _build_event(db, s):
    reps = (
        db.query(Rep)
        .filter(Rep.session_id == s.id)
        .order_by(Rep.rep_number)
        .all()
    )
    rep_items = []
    for r in reps:
        faults = db.query(Fault).filter(Fault.rep_id == r.id).all()
        fault_items = []
        for f in faults:
            code = normalize_fault(f.fault_text)
            if code:
                fault_items.append({"code": code, "fault_text": f.fault_text})
        rep_items.append({
            "rep_number": r.rep_number,
            "rom": r.rom,
            "max_angle": r.max_angle,
            "min_angle": r.min_angle,
            "duration_s": r.duration_s,
            "quality": normalize_quality(r.quality_score),
            "faults": fault_items,
        })

    history = []
    prev = (
        db.query(SessionModel)
        .filter(
            SessionModel.patient_id == s.patient_id,
            SessionModel.exercise == s.exercise,
            SessionModel.id < s.id,
        )
        .order_by(SessionModel.id.desc())      # newest-first: metrics.js reverses internally
        .limit(10)
        .all()
    )
    for h in prev:
        history.append({
            "session_id": h.id,
            "date": h.date,
            "total_reps": h.total_reps,
            "mean_rom": h.mean_rom,
            "mean_quality": normalize_quality(h.mean_quality),
            "fault_counts": _fault_counts_for_session(db, h.id),
        })

    return {
        "contract_version": CONTRACT_VERSION,
        "request_id": event_request_id(s),
        "patient": {"id": s.patient_id},
        "prescription": _prescription_snapshot(db, s),
        "session": {
            "session_id": s.id,
            "date": s.date,
            "exercise": s.exercise,
            "total_reps": s.total_reps,
            "mean_rom": s.mean_rom,
            "mean_quality": normalize_quality(s.mean_quality),
            "reps": rep_items,
        },
        "history": history,
    }


def send_session_event(session_id: int):
    """Background task: POST the session event to n8n. Never raises to caller."""
    if not AGENTS_ENABLED:
        log.info("agents disabled; skipping session %s", session_id)
        return
    db = SessionLocal()
    try:
        s = db.query(SessionModel).filter(SessionModel.id == session_id).first()
        if not s:
            log.warning("session %s not found; skipping event", session_id)
            return
        event = _build_event(db, s)
    finally:
        db.close()

    headers = {"Content-Type": "application/json"}
    if AGENT_KEY:
        headers["X-Agent-Key"] = AGENT_KEY
    attempts = int(os.getenv("AGENT_DISPATCH_ATTEMPTS", "3"))
    delay = 2
    for attempt in range(1, attempts + 1):
        try:
            resp = requests.post(
                N8N_WEBHOOK_URL, json=event, headers=headers, timeout=(3, 10)
            )
            resp.raise_for_status()
            log.info("session %s -> n8n ok (%s) on attempt %s", session_id, resp.status_code, attempt)
            return
        except requests.RequestException as e:
            log.error("session %s -> n8n attempt %s/%s failed: %s", session_id, attempt, attempts, e)
            if attempt < attempts:
                time.sleep(delay)
                delay = min(delay * 2, 30)
    log.error("session %s -> n8n giving up after %s attempts", session_id, attempts)


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------
def _check_agent_key(x_agent_key: Optional[str]):
    if not AGENT_KEY:
        raise HTTPException(status_code=503, detail="Agent authentication is not configured")
    if not x_agent_key or not hmac.compare_digest(x_agent_key, AGENT_KEY):
        raise HTTPException(status_code=401, detail="Invalid agent key")


def _clinician_id(authorization: Optional[str] = Header(None)) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    token = authorization.split(" ", 1)[1]
    from main import get_current_physio          # deferred: avoids circular import
    physio = get_current_physio(token)
    return physio["id"]


# ---------------------------------------------------------------------------
# Callback from n8n: store the insights.
# ---------------------------------------------------------------------------
_REQUIRED = {
    "contract_version", "metrics", "assessment",
    "progress", "review", "coaching", "meta",
}
_VALID_STATUS = {"pending_review", "needs_physio_rewrite", "fallback"}


@router.post("/api/sessions/{session_id}/insights")
def receive_insights(
    session_id: int,
    body: dict = Body(...),
    x_agent_key: Optional[str] = Header(None),
    db=Depends(get_db),
):
    _check_agent_key(x_agent_key)

    s = db.query(SessionModel).filter(SessionModel.id == session_id).first()
    if not s:
        raise HTTPException(status_code=404, detail="session not found")

    missing = _REQUIRED - set(body)
    if missing:
        raise HTTPException(status_code=422, detail=f"missing fields: {sorted(missing)}")
    if body.get("contract_version") != CONTRACT_VERSION:
        raise HTTPException(status_code=422, detail="contract_version mismatch")
    if body.get("session_id") not in (None, session_id):
        raise HTTPException(status_code=422, detail="session_id mismatch")

    expected_req = event_request_id(s)
    if body.get("request_id") not in (None, expected_req):
        raise HTTPException(status_code=422, detail="request_id mismatch")
    req_id = body.get("request_id") or expected_req

    coaching = body.get("coaching")
    review = body.get("review")
    if not isinstance(coaching, dict) or not isinstance(review, dict):
        raise HTTPException(status_code=422, detail="coaching/review must be objects")

    status_val = coaching.get("status", "pending_review")
    if status_val not in _VALID_STATUS:
        raise HTTPException(status_code=422, detail=f"invalid coaching status {status_val!r}")

    needs = bool(
        review.get("needs_physio_attention")
        or review.get("needs_attention")
        or any(
            isinstance(flag, dict) and flag.get("severity") == "high"
            for flag in (review.get("flags") or [])
        )
        or status_val in ("fallback", "needs_physio_rewrite")
    )

    row = db.query(AgentInsight).filter(AgentInsight.request_id == req_id).first()
    if row is not None and row.reviewed_at is not None:
        return {"ok": True, "request_id": req_id, "duplicate": True,
                "message": "Reviewed insight preserved"}
    if row is None:
        row = AgentInsight(session_id=session_id, request_id=req_id)
        db.add(row)
    row.payload = json.dumps(body)
    row.needs_attention = needs
    row.coaching_status = status_val
    try:
        db.commit()
    except IntegrityError:
        db.rollback()                            # concurrent duplicate; harmless
    return {"ok": True, "request_id": req_id}


# ---------------------------------------------------------------------------
# Clinician dashboard: read insights + review the coaching draft.
# ---------------------------------------------------------------------------
@router.get("/api/sessions/{session_id}/insights")
def get_insights(
    session_id: int,
    clinician: str = Depends(_clinician_id),
    db=Depends(get_db),
):
    row = (
        db.query(AgentInsight)
        .filter(AgentInsight.session_id == session_id)
        .order_by(AgentInsight.id.desc())
        .first()
    )
    if not row:
        raise HTTPException(status_code=404, detail="no insights yet")
    try:
        data = json.loads(row.payload)
    except (ValueError, TypeError):
        data = {}
    return {
        "id": row.id,
        "session_id": row.session_id,
        "request_id": row.request_id,
        "needs_attention": row.needs_attention,
        "coaching_status": row.coaching_status,
        "reviewed_by": row.reviewed_by,
        "reviewed_at": row.reviewed_at.isoformat() if row.reviewed_at else None,
        **data,
    }


@router.post("/api/insights/{insight_id}/review")
def review_coaching(
    insight_id: int,
    decision: dict = Body(...),
    clinician: str = Depends(_clinician_id),
    db=Depends(get_db),
):
    row = db.query(AgentInsight).filter(AgentInsight.id == insight_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="insight not found")

    action = decision.get("status") or decision.get("action")
    if action == "approve":
        if row.coaching_status not in ("pending_review", "needs_physio_rewrite"):
            raise HTTPException(status_code=409, detail="already reviewed")
        msg = (decision.get("edited_message") or decision.get("message") or "").strip()
        if not msg:
            raise HTTPException(status_code=422, detail="approved coaching cannot be empty")
        try:
            data = json.loads(row.payload)
        except (ValueError, TypeError):
            data = {}
        data.setdefault("coaching", {})
        data["coaching"]["approved_message"] = msg
        data["coaching"]["status"] = "approved"
        row.payload = json.dumps(data)
        row.coaching_status = "approved"
    elif action in ("reject", "needs_physio_rewrite"):
        row.coaching_status = "needs_physio_rewrite"
    else:
        raise HTTPException(status_code=422, detail="unknown review action")

    row.reviewed_by = clinician
    row.reviewed_at = datetime.datetime.utcnow()
    db.commit()
    return {"ok": True, "coaching_status": row.coaching_status, "id": row.id}


# ---------------------------------------------------------------------------
# Patient app: only ever returns physio-APPROVED coaching.
# ---------------------------------------------------------------------------
@router.get("/patient/me/coaching")
def patient_coaching(
    patient_id: int = Depends(current_patient_id),
    db=Depends(get_db),
):
    rows = (
        db.query(AgentInsight)
        .join(SessionModel, SessionModel.id == AgentInsight.session_id)
        .filter(
            SessionModel.patient_id == patient_id,
            AgentInsight.coaching_status == "approved",
        )
        .order_by(AgentInsight.id.desc())
        .all()
    )
    for r in rows:
        try:
            data = json.loads(r.payload)
        except (ValueError, TypeError):
            data = {}
        msg = (data.get("coaching") or {}).get("approved_message")
        if msg:
            return {"message": msg, "session_id": r.session_id}
    return {"message": None}
