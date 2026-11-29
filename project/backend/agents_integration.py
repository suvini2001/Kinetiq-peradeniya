"""
backend/agents_integration.py — FastAPI ↔ n8n multi-agent layer (hardened).
Wire into main.py:
    from agents_integration import router as agents_router, ensure_agent_tables, send_session_event
    app.include_router(agents_router)
    ensure_agent_tables()
and in ai_routes.py finish() / sync.py: background_tasks.add_task(send_session_event, <saved session id>).
"""
import os
import json
import math
import hmac
import logging
import datetime
from typing import Optional

import requests
from fastapi import APIRouter, Depends, HTTPException, Header, Body
from sqlalchemy import Column, Integer, String, Text, Boolean, DateTime, ForeignKey
from jose import JWTError, jwt

from database import get_db, engine, Base, SessionLocal
from models import Session as SessionModel, Rep, Fault, Prescription
from sync import current_patient_id

logger = logging.getLogger(__name__)
router = APIRouter(tags=["agents"])
ALGORITHM = "HS256"


# ---------------------------------------------------------------------------
# Normalisers — the Python scorer emits quality 0..100 and fault SENTENCES; the
# agent contract expects quality 0..1 and stable fault codes.
# ---------------------------------------------------------------------------
def normalize_quality(value):
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 100:
        return None
    return round(value / 100.0, 4)


_FAULT_MAP = {
    "keep your back straight": "TRUNK_LEAN",
    "keep your shoulders level": "SHOULDER_HIKE",
    "keep your shoulder down": "SHOULDER_HIKE",
    "moving too fast — slow down and control the movement": "TOO_FAST",
    "moving too fast": "TOO_FAST",
    "incomplete flexion — try to bend your elbow a little further": "ROM_INCOMPLETE_FLEX",
    "raise your arm a little higher": "ROM_INCOMPLETE_RAISE",
    "incomplete extension — straighten your arm fully between reps": "ROM_INCOMPLETE_EXTEND",
    "lower your arm fully between reps": "ROM_INCOMPLETE_LOWER",
}


def normalize_fault(text):
    """Map a known fault sentence to a stable code; unknown text passes through unchanged."""
    if not text:
        return text
    return _FAULT_MAP.get(str(text).strip().lower(), text)


def event_request_id(session) -> str:
    return session.session_uuid or f"session-{session.id}"


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------
class AgentInsight(Base):
    __tablename__ = "agent_insights"
    id = Column(Integer, primary_key=True)
    session_id = Column(Integer, ForeignKey("sessions.id"), index=True)
    request_id = Column(String(64), unique=True)
    payload = Column(Text)
    needs_attention = Column(Boolean, default=False)
    coaching_status = Column(String(32), default="pending_review")
    reviewed_by = Column(String(64), nullable=True)
    reviewed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)


def ensure_agent_tables():
    AgentInsight.__table__.create(bind=engine, checkfirst=True)


# ---------------------------------------------------------------------------
# OUT: build the event and POST it to n8n
# ---------------------------------------------------------------------------
def _build_event(session_id: int, db) -> Optional[dict]:
    s = db.query(SessionModel).filter(SessionModel.id == session_id).first()
    if s is None:
        return None

    # Prefer the prescription snapshot saved with the session; fall back to latest.
    rx = (db.query(Prescription)
            .filter(Prescription.patient_id == s.patient_id)
            .order_by(Prescription.created_at.desc()).first())
    try:
        raw = json.loads(s.raw_json or "{}")
    except (ValueError, TypeError):
        raw = {}
    snapshot = raw.get("prescription") or {}
    prescription = {
        "exercise": snapshot.get("exercise", s.exercise),
        "target_reps": snapshot.get("target_reps", rx.target_reps if (rx and not snapshot) else None),
        "target_rom": snapshot.get("target_rom", rx.target_rom if (rx and not snapshot) else None),
    }

    reps = []
    for r in db.query(Rep).filter(Rep.session_id == s.id).order_by(Rep.rep_number):
        faults = db.query(Fault).filter(Fault.rep_id == r.id).all()
        reps.append({
            "rep_number": r.rep_number, "max_angle": r.max_angle, "min_angle": r.min_angle,
            "rom": r.rom, "duration_s": r.duration_s,
            "quality_score": normalize_quality(r.quality_score),
            "faults": [{"code": normalize_fault(f.fault_text), "fault_text": f.fault_text} for f in faults],
        })

    # prior sessions for this exercise, older than this one (id < s.id), newest first
    prior = (db.query(SessionModel)
               .filter(SessionModel.patient_id == s.patient_id,
                       SessionModel.exercise == s.exercise,
                       SessionModel.id < s.id)
               .order_by(SessionModel.id.desc()).limit(10).all())
    history = []
    for h in prior:
        fc = {}
        for r in db.query(Rep).filter(Rep.session_id == h.id):
            for f in db.query(Fault).filter(Fault.rep_id == r.id):
                code = normalize_fault(f.fault_text)
                fc[code] = fc.get(code, 0) + 1
        history.append({"session_id": h.id, "date": h.date, "total_reps": h.total_reps,
                        "mean_rom": h.mean_rom, "mean_quality": normalize_quality(h.mean_quality),
                        "fault_counts": fc})

    return {
        "contract_version": "1.0", "event": "session.completed",
        "request_id": event_request_id(s),
        "sent_at": datetime.datetime.utcnow().isoformat() + "Z",
        "patient": {"id": s.patient_id},
        "prescription": prescription,
        "session": {
            "session_id": s.id, "date": s.date, "exercise": s.exercise,
            "total_reps": s.total_reps, "mean_rom": s.mean_rom,
            "mean_quality": normalize_quality(s.mean_quality),
            "incomplete_attempts": 0, "reps": reps,
        },
        "history": history,
    }


def send_session_event(session_id: int) -> None:
    if os.getenv("AGENTS_ENABLED", "false").lower() != "true":
        return
    url = os.getenv("N8N_WEBHOOK_URL")
    key = os.getenv("AGENT_KEY")
    if not url or not key:
        logger.error("Agent integration is not configured (N8N_WEBHOOK_URL / AGENT_KEY)")
        return
    db = SessionLocal()
    try:
        event = _build_event(session_id, db)
    except Exception:
        logger.exception("Could not build session event for %s", session_id)
        return
    finally:
        db.close()
    if event is None:
        logger.warning("Session %s not found", session_id)
        return
    try:
        resp = requests.post(url, json=event, timeout=(3, 10),
                             headers={"X-Agent-Key": key, "Content-Type": "application/json"})
        resp.raise_for_status()
        logger.info("Session %s accepted by n8n", session_id)
    except requests.RequestException:
        logger.exception("n8n dispatch failed for session %s", session_id)


# ---------------------------------------------------------------------------
# IN: n8n posts finished insights back (idempotent + validated)
# ---------------------------------------------------------------------------
def _check_agent_key(x_agent_key: Optional[str]):
    expected = os.getenv("AGENT_KEY", "")
    if not expected or not x_agent_key or not hmac.compare_digest(expected, x_agent_key):
        raise HTTPException(401, "Invalid agent key")


@router.post("/api/sessions/{session_id}/insights")
def receive_insights(session_id: int, body: dict = Body(...),
                     x_agent_key: Optional[str] = Header(None), db=Depends(get_db)):
    _check_agent_key(x_agent_key)

    session = db.query(SessionModel).filter(SessionModel.id == session_id).first()
    if session is None:
        raise HTTPException(404, "Session not found")
    if body.get("session_id") != session_id:
        raise HTTPException(400, "Session ID mismatch")
    if body.get("request_id") != event_request_id(session):
        raise HTTPException(400, "Request ID mismatch")

    required = {"contract_version", "metrics", "assessment", "progress", "review", "coaching", "meta"}
    if not required.issubset(body):
        raise HTTPException(422, "Incomplete agent insights")
    if body.get("contract_version") != "1.0":
        raise HTTPException(422, "Unsupported contract version")
    if not isinstance(body["coaching"], dict) or not isinstance(body["review"], dict):
        raise HTTPException(422, "Invalid coaching/review output")

    # The agent may NEVER approve patient-facing coaching — only a clinician can.
    status = body["coaching"].get("status")
    if status not in ("pending_review", "needs_physio_rewrite", "fallback"):
        raise HTTPException(422, "Agent cannot approve patient coaching")

    req_id = body["request_id"]
    existing = db.query(AgentInsight).filter(AgentInsight.request_id == req_id).first()
    if existing:
        return {"status": "duplicate", "id": existing.id}

    review = body.get("review") or {}
    row = AgentInsight(
        session_id=session_id, request_id=req_id, payload=json.dumps(body),
        needs_attention=bool(review.get("needs_physio_attention")),
        coaching_status=status if status in ("pending_review", "needs_physio_rewrite") else "pending_review",
    )
    db.add(row); db.commit(); db.refresh(row)
    return {"status": "stored", "id": row.id}


# ---------------------------------------------------------------------------
# READ
# ---------------------------------------------------------------------------
def _clinician_id(authorization: Optional[str] = Header(None)) -> str:
    bad = HTTPException(401, "Clinician authentication required")
    if not authorization or not authorization.lower().startswith("bearer "):
        raise bad
    token = authorization.split(" ", 1)[1]
    from main import get_current_physio          # deferred: avoids a circular import
    physio = get_current_physio(token)           # verifies the token (raises 401 if bad)
    return str(physio["id"])


@router.get("/api/sessions/{session_id}/insights")
def get_insights(session_id: int, clinician: str = Depends(_clinician_id), db=Depends(get_db)):
    row = (db.query(AgentInsight).filter(AgentInsight.session_id == session_id)
             .order_by(AgentInsight.id.desc()).first())
    if not row:
        raise HTTPException(404, "No insights yet")
    return {"id": row.id, "session_id": session_id, "needs_attention": row.needs_attention,
            "coaching_status": row.coaching_status, "insights": json.loads(row.payload)}


@router.get("/patient/me/coaching")
def my_coaching(patient_id: int = Depends(current_patient_id), db=Depends(get_db)):
    rows = (db.query(AgentInsight).join(SessionModel, AgentInsight.session_id == SessionModel.id)
              .filter(SessionModel.patient_id == patient_id,
                      AgentInsight.coaching_status == "approved")
              .order_by(AgentInsight.id.desc()).limit(1).all())
    if not rows:
        return {"message": None}
    coaching = (json.loads(rows[0].payload).get("coaching") or {})
    return {"message": coaching.get("patient_message")}


@router.post("/api/insights/{insight_id}/review")
def review_coaching(insight_id: int, decision: dict = Body(...),
                    clinician: str = Depends(_clinician_id), db=Depends(get_db)):
    row = db.query(AgentInsight).filter(AgentInsight.id == insight_id).first()
    if not row:
        raise HTTPException(404, "Not found")
    status = decision.get("status")
    if status not in ("approved", "rejected", "pending_review"):
        raise HTTPException(400, "status must be approved|rejected|pending_review")

    if status == "approved":
        if row.coaching_status != "pending_review":
            raise HTTPException(409, "Only pending coaching can be approved")
        data = json.loads(row.payload)
        message = decision.get("edited_message", (data.get("coaching") or {}).get("patient_message", ""))
        if not isinstance(message, str) or not message.strip():
            raise HTTPException(422, "Cannot approve an empty message")
        data.setdefault("coaching", {})["patient_message"] = message
        row.payload = json.dumps(data)

    row.coaching_status = status
    row.reviewed_by = clinician
    row.reviewed_at = datetime.datetime.utcnow()
    db.commit()
    return {"status": "ok", "coaching_status": row.coaching_status}