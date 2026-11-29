#!/usr/bin/env python3
"""
apply_doc_fixes.py  --  field-alignment & robustness fixes from the integration
review (backend Part A #1-#4 + frontend Part C). Does NOT touch any n8n / agent
workflow JSON, and does NOT change normalize_quality (your dual-scale version is
kept on purpose).

Run from the repo root (folder containing project/):
    python3 apply_doc_fixes.py

Idempotent: each edit is guarded and skipped if already present. A .bak is
written next to a file the first time it changes.
"""
import os, sys, json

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

EDITS = json.loads('[{"rel": "project/backend/agents_integration.py", "label": "backend #1 history (same-exercise, newest-first, limit 10)", "guard": "SessionModel.exercise == s.exercise", "anchor": "    prev = (\\n        db.query(SessionModel)\\n        .filter(SessionModel.patient_id == s.patient_id, SessionModel.id < s.id)\\n        .order_by(SessionModel.id)\\n        .all()\\n    )\\n", "insert": "    prev = (\\n        db.query(SessionModel)\\n        .filter(\\n            SessionModel.patient_id == s.patient_id,\\n            SessionModel.exercise == s.exercise,\\n            SessionModel.id < s.id,\\n        )\\n        .order_by(SessionModel.id.desc())      # newest-first: metrics.js reverses internally\\n        .limit(10)\\n        .all()\\n    )\\n", "mode": "replace"}, {"rel": "project/backend/agents_integration.py", "label": "backend #2 attention flags (needs_physio_attention + severity + fallback)", "guard": "needs_physio_attention", "anchor": "    needs = bool(review.get(\\"needs_attention\\")\\n                 or (body.get(\\"meta\\") or {}).get(\\"needs_attention\\"))\\n", "insert": "    needs = bool(\\n        review.get(\\"needs_physio_attention\\")\\n        or review.get(\\"needs_attention\\")\\n        or any(\\n            isinstance(flag, dict) and flag.get(\\"severity\\") == \\"high\\"\\n            for flag in (review.get(\\"flags\\") or [])\\n        )\\n        or status_val in (\\"fallback\\", \\"needs_physio_rewrite\\")\\n    )\\n", "mode": "replace"}, {"rel": "project/backend/agents_integration.py", "label": "backend #3 _check_agent_key (503 when AGENT_KEY unset)", "guard": "Agent authentication is not configured", "anchor": "def _check_agent_key(x_agent_key: Optional[str]):\\n    if not AGENT_KEY:                           # not configured -> allow (dev)\\n        return\\n    if not x_agent_key or not hmac.compare_digest(x_agent_key, AGENT_KEY):\\n        raise HTTPException(status_code=401, detail=\\"bad agent key\\")\\n", "insert": "def _check_agent_key(x_agent_key: Optional[str]):\\n    if not AGENT_KEY:\\n        raise HTTPException(status_code=503, detail=\\"Agent authentication is not configured\\")\\n    if not x_agent_key or not hmac.compare_digest(x_agent_key, AGENT_KEY):\\n        raise HTTPException(status_code=401, detail=\\"Invalid agent key\\")\\n", "mode": "replace"}, {"rel": "project/backend/agents_integration.py", "label": "backend #4 duplicate-callback guard (preserve reviewed insight)", "guard": "Reviewed insight preserved", "anchor": "    row = db.query(AgentInsight).filter(AgentInsight.request_id == req_id).first()\\n", "insert": "    row = db.query(AgentInsight).filter(AgentInsight.request_id == req_id).first()\\n    if row is not None and row.reviewed_at is not None:\\n        return {\\"ok\\": True, \\"request_id\\": req_id, \\"duplicate\\": True,\\n                \\"message\\": \\"Reviewed insight preserved\\"}\\n", "mode": "replace"}, {"rel": "project/dashboard/src/components/AgentInsights.jsx", "label": "frontend load()+polling effect (patient_message + 3s poll while pending)", "guard": "function poll()", "anchor": "  function load() {\\n    api.getInsights(sessionId)\\n      .then(({ data }) => {\\n        setData(data)\\n        const c = data.coaching || {}\\n        setDraft(c.approved_message || c.draft || c.message || \'\')\\n        setError(\'\')\\n      })\\n      .catch(err => {\\n        if (err.response?.status === 404) setError(\'pending\')\\n        else setError(\'Could not load AI insights.\')\\n      })\\n  }\\n\\n  useEffect(() => { setData(null); setError(\'\'); load() }, [sessionId])\\n", "insert": "  function load() {\\n    return api.getInsights(sessionId)\\n      .then(({ data }) => {\\n        setData(data)\\n        const c = data.coaching || {}\\n        setDraft(c.approved_message || c.patient_message || c.draft || c.message || \'\')\\n        setError(\'\')\\n      })\\n      .catch(err => {\\n        if (err.response?.status === 404) setError(\'pending\')\\n        else setError(\'Could not load AI insights.\')\\n      })\\n  }\\n\\n  useEffect(() => {\\n    let active = true\\n    let timer\\n    setData(null); setError(\'\'); setDraft(\'\')\\n    function poll() {\\n      api.getInsights(sessionId)\\n        .then(({ data }) => {\\n          if (!active) return\\n          const c = data.coaching || {}\\n          setData(data)\\n          setDraft(c.approved_message || c.patient_message || c.draft || c.message || \'\')\\n          setError(\'\')\\n        })\\n        .catch(err => {\\n          if (!active) return\\n          if (err.response?.status === 404) { setError(\'pending\'); timer = setTimeout(poll, 3000) }\\n          else setError(\'Could not load AI insights.\')\\n        })\\n    }\\n    poll()\\n    return () => { active = false; clearTimeout(timer) }\\n  }, [sessionId])\\n", "mode": "replace"}, {"rel": "project/dashboard/src/components/AgentInsights.jsx", "label": "frontend assessment summary_for_physio", "guard": "assessment.summary_for_physio", "anchor": "      {assessment.summary && (\\n        <section>\\n          <p className=\\"text-xs text-slate-500 mb-1\\">Assessment</p>\\n          <p className=\\"text-sm text-slate-200\\">{assessment.summary}</p>\\n        </section>\\n      )}\\n", "insert": "      {(assessment.summary_for_physio || assessment.summary) && (\\n        <section>\\n          <p className=\\"text-xs text-slate-500 mb-1\\">Assessment</p>\\n          <p className=\\"text-sm text-slate-200\\">{assessment.summary_for_physio || assessment.summary}</p>\\n        </section>\\n      )}\\n", "mode": "replace"}, {"rel": "project/dashboard/src/components/AgentInsights.jsx", "label": "frontend progress summary_for_physio", "guard": "progress.summary_for_physio", "anchor": "      {progress.summary && (\\n        <section>\\n          <p className=\\"text-xs text-slate-500 mb-1\\">Progress {progress.trend ? `(${progress.trend})` : \'\'}</p>\\n          <p className=\\"text-sm text-slate-200\\">{progress.summary}</p>\\n        </section>\\n      )}\\n", "insert": "      {(progress.summary_for_physio || progress.summary) && (\\n        <section>\\n          <p className=\\"text-xs text-slate-500 mb-1\\">Progress {progress.trend ? `(${progress.trend})` : \'\'}</p>\\n          <p className=\\"text-sm text-slate-200\\">{progress.summary_for_physio || progress.summary}</p>\\n        </section>\\n      )}\\n", "mode": "replace"}, {"rel": "project/dashboard/src/components/AgentInsights.jsx", "label": "frontend validation warnings block", "guard": "validation_errors", "anchor": "      <section>\\n        <p className=\\"text-xs text-slate-500 mb-1\\">Coaching draft {pending ? \'(review before sending to patient)\' : \'\'}</p>\\n", "insert": "      {data.meta?.validation_errors?.length > 0 && (\\n        <section className=\\"border border-amber-800 rounded-lg p-3\\">\\n          <h3 className=\\"text-sm text-amber-400 mb-1\\">Validation warnings</h3>\\n          <ul className=\\"list-disc list-inside text-sm text-amber-300\\">\\n            {data.meta.validation_errors.map((m, i) => <li key={i}>{m}</li>)}\\n          </ul>\\n        </section>\\n      )}\\n\\n      <section>\\n        <p className=\\"text-xs text-slate-500 mb-1\\">Coaching draft {pending ? \'(review before sending to patient)\' : \'\'}</p>\\n", "mode": "replace"}]')

ok, warn = [], []
seen_backup = set()

def backup(path):
    b = path + ".bak2"
    if path not in seen_backup and os.path.exists(path) and not os.path.exists(b):
        with open(path, encoding="utf-8") as f: data = f.read()
        with open(b, "w", encoding="utf-8") as f: f.write(data)
    seen_backup.add(path)

for e in EDITS:
    path = os.path.join(ROOT, *e["rel"].split("/"))
    label = e["label"]
    if not os.path.exists(path):
        warn.append("MISSING file for: " + label); continue
    with open(path, encoding="utf-8") as f: txt = f.read()
    if e["guard"] in txt:
        ok.append("skip  " + label + " (already applied)"); continue
    if e["anchor"] not in txt:
        warn.append("ANCHOR NOT FOUND: " + label + "  -> apply by hand"); continue
    backup(path)
    txt = txt.replace(e["anchor"], e["insert"], 1)
    with open(path, "w", encoding="utf-8") as f: f.write(txt)
    ok.append("apply " + label)

print("\n=== integration review fixes (backend #1-#4 + frontend) ===")
for m in ok:   print("  [ok]   " + m)
for m in warn: print("  [WARN] " + m)
print("\nBackups: *.bak2 next to each changed file.")
print("NOT changed on purpose: normalize_quality (#5), and all n8n workflow JSON.")
if warn: print("Some steps need a manual look (see [WARN]).")
else:    print("All steps applied cleanly.")
