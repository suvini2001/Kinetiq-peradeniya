#!/usr/bin/env python3
"""
apply_network_fixes.py  --  offline-sync security hardening (networking section
of the review). Backend only. Does NOT touch n8n / agent workflow JSON, and does
NOT re-enable any disabled endpoint.

What it does:
  main.py : mount the offline sync router ONLY when OFFLINE_SYNC_ENABLED=true
  sync.py : scope duplicate-UUID lookups to the authenticated patient (both the
            normal path and the IntegrityError race branch), and isolate chunk
            upload folders per patient with strict upload_id validation.

Run from the repo root (folder containing project/):
    python3 apply_network_fixes.py

Idempotent: guarded edits, skipped if already present. Writes *.bak3 backups.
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
    sys.exit("ERROR: run from the repo root (the folder that contains project/).")

EDITS = json.loads('[{"rel": "project/backend/main.py", "label": "main.py gate sync_router behind OFFLINE_SYNC_ENABLED", "guard": "OFFLINE_SYNC_ENABLED", "anchor": "app.include_router(sync_router)\\n", "insert": "if os.getenv(\\"OFFLINE_SYNC_ENABLED\\", \\"false\\").lower() == \\"true\\":\\n    app.include_router(sync_router)\\n"}, {"rel": "project/backend/sync.py", "label": "sync.py import re", "guard": "\\nimport re\\n", "anchor": "import os\\n", "insert": "import os\\nimport re\\n"}, {"rel": "project/backend/sync.py", "label": "sync.py duplicate ownership check (primary)", "guard": "Session identifier conflict", "anchor": "        if existing is not None:\\n            results.append({\\"session_uuid\\": s.session_uuid, \\"status\\": \\"duplicate\\",\\n                            \\"session_id\\": existing.id})\\n            continue\\n", "insert": "        if existing is not None:\\n            if existing.patient_id != patient_id:\\n                raise HTTPException(409, \\"Session identifier conflict\\")\\n            results.append({\\"session_uuid\\": s.session_uuid, \\"status\\": \\"duplicate\\",\\n                            \\"session_id\\": existing.id})\\n            continue\\n"}, {"rel": "project/backend/sync.py", "label": "sync.py duplicate ownership check (race branch)", "guard": "if dup is not None and dup.patient_id != patient_id", "anchor": "            dup = db.query(SessionModel).filter(\\n                SessionModel.session_uuid == s.session_uuid).first()\\n            results.append({\\"session_uuid\\": s.session_uuid, \\"status\\": \\"duplicate\\",\\n                            \\"session_id\\": dup.id if dup else None})\\n            continue\\n", "insert": "            dup = db.query(SessionModel).filter(\\n                SessionModel.session_uuid == s.session_uuid).first()\\n            if dup is not None and dup.patient_id != patient_id:\\n                raise HTTPException(409, \\"Session identifier conflict\\")\\n            results.append({\\"session_uuid\\": s.session_uuid, \\"status\\": \\"duplicate\\",\\n                            \\"session_id\\": dup.id if dup else None})\\n            continue\\n"}, {"rel": "project/backend/sync.py", "label": "sync.py _upload_path isolated by patient", "guard": "def _upload_path(upload_id: str, patient_id: int)", "anchor": "def _upload_path(upload_id: str) -> Path:\\n    safe = \\"\\".join(c for c in upload_id if c.isalnum() or c in \\"-_\\")[:64]\\n    if not safe:\\n        raise HTTPException(400, \\"Bad upload_id\\")\\n    p = UPLOAD_DIR / safe\\n    p.mkdir(exist_ok=True)\\n    return p\\n", "insert": "def _upload_path(upload_id: str, patient_id: int) -> Path:\\n    if not re.fullmatch(r\\"[A-Za-z0-9_-]{1,64}\\", upload_id):\\n        raise HTTPException(400, \\"Bad upload_id\\")\\n    folder = UPLOAD_DIR / str(patient_id) / upload_id\\n    folder.mkdir(parents=True, exist_ok=True)\\n    return folder\\n"}, {"rel": "project/backend/sync.py", "label": "sync.py call site put_chunk", "guard": "_upload_path(upload_id, patient_id) / f\\"{index:06d}.part\\"", "anchor": "    (_upload_path(upload_id) / f\\"{index:06d}.part\\").write_bytes(body)\\n", "insert": "    (_upload_path(upload_id, patient_id) / f\\"{index:06d}.part\\").write_bytes(body)\\n"}, {"rel": "project/backend/sync.py", "label": "sync.py call site upload_status", "guard": "_upload_path(upload_id, patient_id).glob(\\"*.part\\")", "anchor": "    parts = sorted(int(p.stem) for p in _upload_path(upload_id).glob(\\"*.part\\"))\\n", "insert": "    parts = sorted(int(p.stem) for p in _upload_path(upload_id, patient_id).glob(\\"*.part\\"))\\n"}, {"rel": "project/backend/sync.py", "label": "sync.py call site complete_upload", "guard": "folder = _upload_path(upload_id, patient_id)", "anchor": "    folder = _upload_path(upload_id)\\n", "insert": "    folder = _upload_path(upload_id, patient_id)\\n"}]')
ok, warn = [], []
backed = set()

def backup(path):
    b = path + ".bak3"
    if path not in backed and os.path.exists(path) and not os.path.exists(b):
        with open(path, encoding="utf-8") as f: d = f.read()
        with open(b, "w", encoding="utf-8") as f: f.write(d)
    backed.add(path)

for e in EDITS:
    path = os.path.join(ROOT, *e["rel"].split("/"))
    if not os.path.exists(path):
        warn.append("MISSING file: " + e["label"]); continue
    with open(path, encoding="utf-8") as f: txt = f.read()
    if e["guard"] in txt:
        ok.append("skip  " + e["label"] + " (already applied)"); continue
    if e["anchor"] not in txt:
        warn.append("ANCHOR NOT FOUND: " + e["label"] + "  -> apply by hand"); continue
    backup(path)
    with open(path, "w", encoding="utf-8") as f: f.write(txt.replace(e["anchor"], e["insert"], 1))
    ok.append("apply " + e["label"])

print("\n=== offline-sync security fixes (backend only) ===")
for m in ok:   print("  [ok]   " + m)
for m in warn: print("  [WARN] " + m)
print("\nBackups: *.bak3 next to each changed file.")
print("Reminder: add  OFFLINE_SYNC_ENABLED=false  to your .env (routes stay off until you set true).")
if warn: print("Some steps need a manual look (see [WARN]).")
else:    print("All steps applied cleanly.")
