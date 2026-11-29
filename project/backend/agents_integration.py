"""
backend/agents_integration.py — connects the FastAPI app to the n8n multi-agent layer.
This is the missing seam: after a session is saved, fire it to n8n; receive the
insights back; store and serve them.

Wire into main.py:
    from agents_integration import router as agents_router, ensure_agent_tables, send_session_event
    app.include_router(agents_router)
    ensure_agent_tables()                      # dev: creates the agent_insights table
Then, wherever a session is saved (POST /api/sessions AND the sync endpoint), add:
    background_tasks.add_task(send_session_event, new_session_id)

Env:
    AGENTS_ENABLED=true|false     turn the whole feature on/off without code changes
    N8N_WEBHOOK_URL              e.g. http://localhost:5678/webhook/session-completed
    AGENT_KEY                    shared secret in the X-Agent-Key header (both directions)
"""
import os
import json
import uuid
import datetime
from typing import Optional

import requests
from fastapi import APIRouter, Depends, HTTPException, Header, Body
from sqlalchemy import Column, Integer, String, Text, Boolean, DateTime, ForeignKey
from jose import JWTError, jwt

from database import get_db, engine, Base, SessionLocal
from models import Session as SessionModel, Rep, Fault, Prescription
from sync import current_patient_id            # reuse the patient-token dependency

router = APIRouter(tags=["agents"])
ALGORITHM = "HS256"


# ----------------------------------------------------------------------------
# Storage: one row of insights per session (separate table so a late / failed /
# regenerated insight never touches the session record).
# ----------------------------------------------------------------------------
class AgentInsight(Base):
    __tablename__ = "agent_insights"
    id = Column(Integer, primary_key=True)
    session_id = Column(Integer, ForeignKey("sessions.id"), index=True)
    request_id = Column(String(64), unique=True)       # idempotent callback
    payload = Column(Text)                              # full insights JSON
    needs_attention = Column(Boolean, default=False)
    coaching_status = Column(String(32), default="pending_review")
    reviewed_by = Column(String(64), nullable=True)
    reviewed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)


def ensure_agent_tables():
    """Dev convenience: create the table if it isn't there. Use Alembic in prod."""
    AgentInsight.__table__.create(bind=engine, checkfirst=True)


# ----------------------------------------------------------------------------
# OUT: build the session event and POST it to n8n (runs in a BackgroundTask,
# so saving a session never waits on, or fails because of, the agent layer).
# ----------------------------------------------------------------------------
def _build_event(session_id: int, db) -> Optional[dict]:
    s = db.query(SessionModel).filter(SessionModel.id == session_id).first()
    if s is None:
        return None
    rx = (db.query(Prescription)
            .filter(Prescription.patient_id == s.patient_id)
            .order_by(Prescription.created_at.desc()).first())

    reps = []
    for r in (db.query(Rep).filter(Rep.session_id == s.id).order_by(Rep.rep_number)):
        faults = db.query(Fault).filter(Fault.rep_id == r.id).all()
        reps.append({
            "rep_number": r.rep_number, "max_angle": r.max_angle, "min_angle": r.min_angle,
            "rom": r.rom, "duration_s": r.duration_s, "quality_score": r.quality_score,
            # the engine emits fault sentences, not codes, so label == text for now
            "faults": [{"code": f.fault_text, "fault_text": f.fault_text} for f in faults],
        })

    # last 10 prior sessions for the same exercise, newest first, as summaries
    prior = (db.query(SessionModel)
               .filter(SessionModel.patient_id == s.patient_id,
                       SessionModel.exercise == s.exercise,
                       SessionModel.id != s.id)
               .order_by(SessionModel.id.desc()).limit(10).all())
    history = []
    for h in prior:
        fc = {}
        for r in db.query(Rep).filter(Rep.session_id == h.id):
            for f in db.query(Fault).filter(Fault.rep_id == r.id):
                fc[f.fault_text] = fc.get(f.fault_text, 0) + 1
        history.append({"session_id": h.id, "date": h.date, "total_reps": h.total_reps,
                        "mean_rom": h.mean_rom, "mean_quality": h.mean_quality, "fault_counts": fc})

    return {
        "contract_version": "1.0", "event": "session.completed",
        "request_id": s.session_uuid or str(uuid.uuid4()),
        "sent_at": datetime.datetime.utcnow().isoformat() + "Z",
        "patient": {"id": s.patient_id},
        "prescription": {
            "exercise": rx.exercise if rx else s.exercise,
            "target_reps": rx.target_reps if rx else None,
            "target_rom": rx.target_rom if rx else None,
        },
        "session": {
            "session_id": s.id, "date": s.date, "exercise": s.exercise,
            "total_reps": s.total_reps, "mean_rom": s.mean_rom,
            "mean_quality": s.mean_quality, "incomplete_attempts": 0, "reps": reps,
        },
        "history": history,
    }


def send_session_event(session_id: int) -> None:
    """Background task. Opens its own DB session (the request's may be closed)."""
    if os.getenv("AGENTS_ENABLED", "false").lower() != "true":
        return
    url = os.getenv("N8N_WEBHOOK_URL")
    if not url:
        return
    db = SessionLocal()
    try:
        event = _build_event(session_id, db)
    finally:
        db.close()
    if event is None:
        return
    try:
        requests.post(url, json=event, timeout=5,
                      headers={"X-Agent-Key": os.getenv("AGENT_KEY", "")})
    except requests.RequestException:
        pass        # fire-and-forget; n8n posts the result back when ready


# ----------------------------------------------------------------------------
# IN: n8n posts the finished insights back here (idempotent on request_id).
# ----------------------------------------------------------------------------
def _check_agent_key(x_agent_key: Optional[str]):
    expected = os.getenv("AGENT_KEY", "")
    if not expected or x_agent_key != expected:
        raise HTTPException(401, "Bad agent key")


@router.post("/api/sessions/{session_id}/insights")
def receive_insights(session_id: int, body: dict = Body(...),
                     x_agent_key: Optional[str] = Header(None), db=Depends(get_db)):
    _check_agent_key(x_agent_key)
    req_id = body.get("request_id") or f"sess-{session_id}"
    existing = db.query(AgentInsight).filter(AgentInsight.request_id == req_id).first()
    if existing:
        return {"status": "duplicate", "id": existing.id}
    review = body.get("review") or {}
    coaching = body.get("coaching") or {}
    row = AgentInsight(
        session_id=session_id, request_id=req_id, payload=json.dumps(body),
        needs_attention=bool(review.get("needs_physio_attention")),
        coaching_status=coaching.get("status", "pending_review"),
    )
    db.add(row); db.commit(); db.refresh(row)
    return {"status": "stored", "id": row.id}


# ----------------------------------------------------------------------------
# READ: physio sees full insights; patient sees only approved coaching.
# ----------------------------------------------------------------------------
def _clinician_id(authorization: Optional[str] = Header(None)) -> str:
    bad = HTTPException(401, "Clinician authentication required")
    secret = os.getenv("CLINICIAN_JWT_SECRET")
    if not authorization or not authorization.lower().startswith("bearer ") or not secret:
        raise bad
    try:
        payload = jwt.decode(authorization.split(" ", 1)[1], secret, algorithms=[ALGORITHM])
    except JWTError:
        raise bad
    return str(payload.get("sub", "unknown"))


@router.get("/api/sessions/{session_id}/insights")
def get_insights(session_id: int, clinician: str = Depends(_clinician_id), db=Depends(get_db)):
    row = (db.query(AgentInsight).filter(AgentInsight.session_id == session_id)
             .order_by(AgentInsight.id.desc()).first())
    if not row:
        raise HTTPException(404, "No insights yet")
    return {"session_id": session_id, "needs_attention": row.needs_attention,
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
    row.coaching_status = status
    row.reviewed_by = clinician
    row.reviewed_at = datetime.datetime.utcnow()
    if decision.get("edited_message"):
        data = json.loads(row.payload)
        data.setdefault("coaching", {})["patient_message"] = decision["edited_message"]
        row.payload = json.dumps(data)
    db.commit()
    return {"status": "ok", "coaching_status": row.coaching_status}