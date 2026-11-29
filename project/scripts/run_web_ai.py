"""Run the web API with the separate AI interpreter; never rewrites .env.local."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='Run real model/blank-frame diagnostic, no camera or DB')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    relative = 'Scripts/python.exe' if os.name == 'nt' else 'bin/python'
    configured = os.getenv('AI_PYTHON', '').strip()
    candidates = (ROOT / '.venv-ai' / relative, ROOT / '.venv' / relative, Path(sys.executable))
    python = Path(configured).expanduser().absolute() if configured else next(p for p in candidates if p.is_file())
    if not python.is_file():
        raise SystemExit('AI_PYTHON does not exist; choose a working Python environment.')
    print(f'AI interpreter: {python}', flush=True)
    if args.check:
        cache = ROOT / '.local-ai-cache'
        cache.mkdir(mode=0o700, exist_ok=True)
        env = {**os.environ, 'MPLCONFIGDIR': str(cache), 'XDG_CACHE_HOME': str(cache)}
        subprocess.run([str(python), '-X', 'utf8', str(ROOT / 'backend/ai_worker.py'), '--probe'], cwd=ROOT, env=env, check=True)
        return
    web = ROOT / '.venv-web' / relative
    if not web.is_file():
        web = Path(sys.executable)
    print(f'Web interpreter: {web}', flush=True)
    if not (ROOT / '.env.local').is_file() and not os.getenv('DATABASE_URL'):
        raise SystemExit('Configure the local database and authentication using scripts/configure_web_demo.py first.')
    env = {**os.environ, 'AI_PYTHON': str(python), 'WEB_CONCURRENCY': '1'}
    command = [str(web), '-m', 'uvicorn', 'main:app', '--app-dir', str(ROOT / 'backend'),
               '--host', '127.0.0.1', '--port', str(args.port), '--workers', '1']
    if (ROOT / '.env.local').is_file():
        command += ['--env-file', str(ROOT / '.env.local')]
    subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == '__main__':
    main()
