#!/usr/bin/env python3
"""
apply_integration_patch.py  --  KinetiQ agent<->backend integration, one shot.

Run from the repo root (the folder that contains project/):
    python3 apply_integration_patch.py

Does NOT touch any n8n / agent workflow JSON. It only:
  1. replaces  project/backend/agents_integration.py   (hardened seam + /patient/me/coaching)
  2. creates   project/dashboard/src/components/AgentInsights.jsx
  3. edits     project/dashboard/src/api.js
  4. edits     project/dashboard/src/pages/PatientDetail.jsx
  5. edits     project/dashboard/src/pages/PatientSession.jsx

Safe to run more than once: every edit is guarded and skipped if already present.
A .bak copy is written next to each file the first time it is changed.
"""
import os, sys

AGENTS_PY = r'''"""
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
        .filter(SessionModel.patient_id == s.patient_id, SessionModel.id < s.id)
        .order_by(SessionModel.id)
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
    try:
        resp = requests.post(
            N8N_WEBHOOK_URL, json=event, headers=headers, timeout=(3, 10)
        )
        resp.raise_for_status()
        log.info("session %s -> n8n ok (%s)", session_id, resp.status_code)
    except requests.RequestException as e:
        log.error("session %s -> n8n failed: %s", session_id, e)


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------
def _check_agent_key(x_agent_key: Optional[str]):
    if not AGENT_KEY:                           # not configured -> allow (dev)
        return
    if not x_agent_key or not hmac.compare_digest(x_agent_key, AGENT_KEY):
        raise HTTPException(status_code=401, detail="bad agent key")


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

    needs = bool(review.get("needs_attention")
                 or (body.get("meta") or {}).get("needs_attention"))

    row = db.query(AgentInsight).filter(AgentInsight.request_id == req_id).first()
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
'''

COMPONENT_JSX = r'''import { useEffect, useState } from 'react'
import { api } from '../api'

// Clinician-side panel: shows the AI insights for one session and lets the
// physio approve / reject the coaching draft before the patient can see it.
export default function AgentInsights({ sessionId }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [draft, setDraft] = useState('')
  const [busy, setBusy] = useState(false)

  function load() {
    api.getInsights(sessionId)
      .then(({ data }) => {
        setData(data)
        const c = data.coaching || {}
        setDraft(c.approved_message || c.draft || c.message || '')
        setError('')
      })
      .catch(err => {
        if (err.response?.status === 404) setError('pending')
        else setError('Could not load AI insights.')
      })
  }

  useEffect(() => { setData(null); setError(''); load() }, [sessionId])

  function review(status) {
    setBusy(true)
    api.reviewCoaching(data.id, { status, edited_message: draft })
      .then(() => load())
      .catch(() => setError('Review failed — try again.'))
      .finally(() => setBusy(false))
  }

  if (error === 'pending')
    return (
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 text-sm text-slate-500">
        AI insights not generated yet for this session.
      </div>
    )
  if (error)
    return (
      <div className="bg-slate-900 border border-rose-900 rounded-xl p-5 text-sm text-rose-400">{error}</div>
    )
  if (!data)
    return (
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 text-sm text-slate-500">Loading AI insights…</div>
    )

  const assessment = data.assessment || {}
  const progress = data.progress || {}
  const review_ = data.review || {}
  const coaching = data.coaching || {}
  const flags = review_.safety_flags || review_.flags || []
  const status = data.coaching_status || coaching.status || 'pending_review'
  const pending = status === 'pending_review' || status === 'needs_physio_rewrite'

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 space-y-5">
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-semibold text-white">AI Insights</h2>
        <span className={`text-xs px-2 py-1 rounded-full ${
          status === 'approved' ? 'bg-emerald-900 text-emerald-300'
            : data.needs_attention ? 'bg-rose-900 text-rose-300'
            : 'bg-slate-800 text-slate-400'}`}>
          {status.replace(/_/g, ' ')}
        </span>
      </div>

      {assessment.summary && (
        <section>
          <p className="text-xs text-slate-500 mb-1">Assessment</p>
          <p className="text-sm text-slate-200">{assessment.summary}</p>
        </section>
      )}

      {progress.summary && (
        <section>
          <p className="text-xs text-slate-500 mb-1">Progress {progress.trend ? `(${progress.trend})` : ''}</p>
          <p className="text-sm text-slate-200">{progress.summary}</p>
        </section>
      )}

      {flags.length > 0 && (
        <section>
          <p className="text-xs text-rose-400 mb-1">Safety flags</p>
          <ul className="list-disc list-inside text-sm text-rose-300">
            {flags.map((f, i) => <li key={i}>{typeof f === 'string' ? f : (f.message || f.code)}</li>)}
          </ul>
        </section>
      )}

      <section>
        <p className="text-xs text-slate-500 mb-1">Coaching draft {pending ? '(review before sending to patient)' : ''}</p>
        <textarea
          value={draft}
          onChange={e => setDraft(e.target.value)}
          disabled={!pending || busy}
          rows={3}
          className="w-full bg-slate-950 border border-slate-700 text-sm text-slate-100 rounded-lg px-3 py-2 focus:outline-none focus:border-blue-500 disabled:opacity-60"
        />
        {pending && (
          <div className="flex gap-3 mt-3">
            <button onClick={() => review('approve')} disabled={busy || !draft.trim()}
              className="text-sm font-medium px-4 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white disabled:opacity-40">
              Approve &amp; Send
            </button>
            <button onClick={() => review('reject')} disabled={busy}
              className="text-sm font-medium px-4 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300">
              Reject
            </button>
          </div>
        )}
        {status === 'approved' && (
          <p className="text-xs text-emerald-500 mt-2">Approved{data.reviewed_by ? ` by ${data.reviewed_by}` : ''} — visible to patient.</p>
        )}
      </section>

      {data.agent_trace && (
        <details className="text-xs text-slate-500">
          <summary className="cursor-pointer">Agent trace</summary>
          <pre className="mt-2 whitespace-pre-wrap text-slate-600">{JSON.stringify(data.agent_trace, null, 2)}</pre>
        </details>
      )}
    </div>
  )
}
'''



HERE = os.path.dirname(os.path.abspath(__file__))

def find_root():
    for base in (HERE, os.getcwd(), os.path.join(HERE, "..")):
        base = os.path.abspath(base)
        if os.path.isdir(os.path.join(base, "project", "backend")):
            return base
    return None

ROOT = find_root()
if not ROOT:
    sys.exit("ERROR: run this from the repo root (the folder that contains project/).")

BACKEND = os.path.join(ROOT, "project", "backend")
SRC     = os.path.join(ROOT, "project", "dashboard", "src")

ok, warn = [], []

def backup(path):
    b = path + ".bak"
    if os.path.exists(path) and not os.path.exists(b):
        with open(path, encoding="utf-8") as f: data = f.read()
        with open(b, "w", encoding="utf-8") as f: f.write(data)

def write_full(path, content, label):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    existed = os.path.exists(path)
    if existed: backup(path)
    with open(path, "w", encoding="utf-8") as f: f.write(content)
    ok.append(("overwrote " if existed else "created ") + label)

def edit(path, label, guard, anchor, insert, before=False):
    if not os.path.exists(path):
        warn.append("MISSING " + label + " (" + path + ")"); return
    with open(path, encoding="utf-8") as f: txt = f.read()
    if guard in txt:
        ok.append("skip " + label + " (already applied)"); return
    if anchor not in txt:
        warn.append("ANCHOR NOT FOUND in " + label + " -> apply this one by hand"); return
    backup(path)
    repl = (insert + anchor) if before else (anchor + insert)
    with open(path, "w", encoding="utf-8") as f: f.write(txt.replace(anchor, repl, 1))
    ok.append("patched " + label)

write_full(os.path.join(BACKEND, "agents_integration.py"), AGENTS_PY,
           "project/backend/agents_integration.py")
write_full(os.path.join(SRC, "components", "AgentInsights.jsx"), COMPONENT_JSX,
           "project/dashboard/src/components/AgentInsights.jsx")

api = os.path.join(SRC, "api.js")
edit(api, "api.js clinician calls", "getInsights:",
     "  setPrescription: (data) =>\n"
     "    axios.post(`${BASE}/api/prescriptions`, data, { headers: authHeaders() }),\n",
     "\n  getInsights: (sessionId) =>\n"
     "    axios.get(`${BASE}/api/sessions/${sessionId}/insights`, { headers: authHeaders() }),\n"
     "  reviewCoaching: (insightId, data) =>\n"
     "    axios.post(`${BASE}/api/insights/${insightId}/review`, data, { headers: authHeaders() }),\n")
edit(api, "api.js patient getCoaching", "getCoaching:",
     "export const patientApi = {\n",
     "  getCoaching: () => patientClient.get('/patient/me/coaching'),\n")

pd = os.path.join(SRC, "pages", "PatientDetail.jsx")
edit(pd, "PatientDetail import", "components/AgentInsights",
     "import { api } from '../api'\n",
     "import AgentInsights from '../components/AgentInsights'\n")
edit(pd, "PatientDetail render", "<AgentInsights",
     "                </select>\n              </div>\n",
     "\n              <AgentInsights key={selectedSession.id} sessionId={selectedSession.id} />\n")

ps = os.path.join(SRC, "pages", "PatientSession.jsx")
edit(ps, "PatientSession state", "const [coaching",
     "  const [error, setError] = useState('')\n",
     "  const [coaching, setCoaching] = useState(null)\n")
edit(ps, "PatientSession poll effect", "patientApi.getCoaching",
     "    return () => { active = false }\n  }, [])\n",
     "\n  useEffect(() => {\n"
     "    let on = true\n"
     "    const load = () => patientApi.getCoaching()\n"
     "      .then(({ data }) => { if (on) setCoaching(data.message || null) })\n"
     "      .catch(() => {})\n"
     "    load()\n"
     "    const t = setInterval(load, 15000)\n"
     "    return () => { on = false; clearInterval(t) }\n"
     "  }, [])\n")
edit(ps, "PatientSession banner", "physiotherapist's latest feedback",
     "          {/* LAST SESSION */}\n",
     "          {coaching && (\n"
     "            <div className=\"mb-6 rounded-2xl border border-emerald-800 bg-emerald-950 p-5\">\n"
     "              <p className=\"mb-2 text-xs text-emerald-400\">Your physiotherapist's latest feedback</p>\n"
     "              <p className=\"text-sm text-slate-100\">{coaching}</p>\n"
     "            </div>\n"
     "          )}\n\n",
     before=True)

print("\n=== KinetiQ integration patch ===")
for m in ok:   print("  [ok]   " + m)
for m in warn: print("  [WARN] " + m)
print("\nDone. Backups saved as *.bak next to each changed file.")
if warn:
    print("Some steps need a manual look (see [WARN] above).")
else:
    print("All steps applied cleanly.")
