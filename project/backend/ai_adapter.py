"""Bounded private subprocess adapter. No camera, research packages or DB in API process.

Run one Uvicorn process: active sessions are deliberately local/in-memory.
Client-provided measurements are never accepted. Only worker outputs can be saved.
"""
import base64
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
MAX_FRAME_BYTES = 256 * 1024
RUNTIME_CACHE = ROOT / '.local-ai-cache'
RUNTIME_CACHE.mkdir(mode=0o700, exist_ok=True)
log = logging.getLogger(__name__)


def resolve_ai_python():
    """Honor explicit configuration; otherwise prefer isolated AI, then active Python."""
    configured = os.getenv('AI_PYTHON', '').strip()
    if configured:
        return Path(configured).expanduser().absolute()
    relative = 'Scripts/python.exe' if os.name == 'nt' else 'bin/python'
    for candidate in (ROOT / '.venv-ai' / relative, ROOT / '.venv' / relative):
        if candidate.is_file():
            return candidate.absolute()
    return Path(sys.executable).absolute()


class AIError(Exception):
    def __init__(self, status, detail):
        self.status, self.detail = status, detail
        super().__init__(detail)


class Worker:
    """One private worker process, with bounded cross-platform pipe I/O."""

    def __init__(self, python):
        self.temp = tempfile.TemporaryDirectory(prefix='physiotrack-worker-')
        keep = ('PATH', 'SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP', 'TMPDIR', 'COMSPEC', 'PATHEXT')
        env = {key: os.environ[key] for key in keep if key in os.environ}
        env.update(HOME=self.temp.name, USERPROFILE=self.temp.name, MPLCONFIGDIR=str(RUNTIME_CACHE),
                   XDG_CACHE_HOME=str(RUNTIME_CACHE), PYTHONDONTWRITEBYTECODE='1',
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TF_CPP_MIN_LOG_LEVEL='2')
        self.env = env
        self.closed = False
        try:
            self.process = subprocess.Popen([str(python), '-X', 'utf8', '-u', str(ROOT / 'backend/ai_worker.py')],
                                            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=None if os.getenv('AI_DEBUG') == '1' else subprocess.DEVNULL, bufsize=-1)
        except Exception:
            self.temp.cleanup()
            raise

    def call(self, message):
        # Windows select() cannot wait on subprocess pipes. A daemon thread
        # covers both writing and reading, so the same timeout bounds both.
        timeout = 90 if message.get('op') == 'start' else 20
        result = queue.Queue(maxsize=1)
        limit = 2 * 1024 * 1024

        def exchange():
            try:
                self.process.stdin.write((json.dumps(message) + '\n').encode())
                self.process.stdin.flush()
                line = self.process.stdout.readline(limit + 1)
                if not line or len(line) > limit or not line.endswith(b'\n'):
                    raise RuntimeError('Invalid worker response')
                result.put((True, json.loads(line)))
            except Exception as error:
                result.put((False, error))

        try:
            if self.closed:
                raise RuntimeError('Worker already closed')
            threading.Thread(target=exchange, daemon=True).start()
            ok, reply = result.get(timeout=timeout)
            if not ok:
                raise reply
            if not reply.get('ok'):
                if message.get('op') == 'start':
                    log.error('AI worker startup rejected: %s', reply.get('detail', 'unknown error'))
                    raise AIError(503, 'AI startup failed. Run the diagnostic in the backend terminal.')
                raise AIError(422, 'Invalid frame. Send a 640 x 480 JPEG no larger than 256 KiB.')
            return reply['result']
        except AIError:
            raise
        except Exception as error:
            self.close()
            raise AIError(503, 'AI worker stopped or timed out. Stop and restart the session.') from error

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
        for pipe in (self.process.stdin, self.process.stdout):
            try:
                pipe.close()
            except Exception:
                pass
        try:
            self.temp.cleanup()
        except Exception:
            pass  # Windows may still hold the folder briefly


@dataclass
class ActiveSession:
    patient_id: int
    prescription: dict
    worker: Worker
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created: float = field(default_factory=time.monotonic)
    touched: float = field(default_factory=time.monotonic)
    last_frame: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)
    latest: dict = field(default_factory=dict)
    summary: dict | None = None
    saved_id: int | None = None


class AIAdapter:
    def __init__(self):
        self.sessions = {}
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.thread = None
        self.probe_cache = None
        self.probe_time = 0
        self.probe_lock = threading.Lock()

    def status(self):
        python = resolve_ai_python()
        if not python.is_file():
            log.error('Configured AI interpreter does not exist: %s', python)
            return dict(available=False, mode='simulation_only', reason='AI interpreter not found. Check AI_PYTHON and run the diagnostic.', clinical_uploads_enabled=False)
        with self.probe_lock:
            if self.probe_cache and self.probe_cache.get('available') and time.monotonic() - self.probe_time < 30:
                return self.probe_cache
            worker = None
            try:
                worker = Worker(python)
                worker.call(dict(op='start', exercise='elbow_flexion', side='right', target_reps=1))
                result = dict(available=True, mode='research_pipeline', clinical_uploads_enabled=False,
                              research_results_enabled=True, reason='Real camera inference; research prototype, not clinically validated.')
            except Exception:
                log.exception('AI startup probe failed using %s (AI_DEBUG=1 enables worker stderr)', python)
                result = dict(available=False, mode='simulation_only', clinical_uploads_enabled=False,
                              reason='AI runtime or model failed its startup check. Run scripts/run_web_ai.py --check and retry.')
            finally:
                if worker:
                    worker.close()
            self.probe_cache, self.probe_time = result, time.monotonic()
            return result

    def start(self, patient_id, prescription, side):
        status = self.status()
        if not status['available']:
            raise AIError(503, status['reason'])
        with self.lock:
            self.reap()
            active = [s for s in self.sessions.values() if not s.worker.closed]
            if any(s.patient_id == patient_id for s in active):
                raise AIError(409, 'An AI session is already active. Stop it or wait 60 seconds for idle cleanup.')
            if len(active) >= 2 or len(self.sessions) >= 64:
                raise AIError(429, 'AI capacity reached. Try again shortly.')
            try:
                worker = Worker(resolve_ai_python())
            except Exception as error:
                raise AIError(503, 'Could not start AI runtime') from error
            try:
                ready = worker.call(dict(op='start', exercise=prescription['exercise'], side=side,
                                         target_reps=prescription['target_reps']))
            except Exception:
                worker.close()
                raise
            entry = ActiveSession(patient_id, {**prescription, 'side': side}, worker)
            entry.latest = dict(phase='READY', rep_count=0, source='research_pipeline', is_simulation=False)
            self.sessions[entry.id] = entry
            if self.thread is None or not self.thread.is_alive():
                self.stop.clear()
                self.thread = threading.Thread(target=self._reaper, daemon=True)
                self.thread.start()
            return dict(session_id=entry.id, prescription=entry.prescription, source=ready['source'],
                        max_frame_bytes=MAX_FRAME_BYTES, width=640, height=480, max_fps=20)

    def is_expired(self, entry):
        now = time.monotonic()
        terminal_phases = {'COMPLETE', 'CALIBRATION_FAILED', 'TRACKING_LOST'}
        finished = entry.latest.get('phase') in terminal_phases or entry.summary is not None
        idle_timeout = 300 if finished else 60
        return now - entry.created > 900 or now - entry.touched > idle_timeout

    @contextmanager
    def owned(self, session_id, patient_id, wait=False):
        with self.lock:
            entry = self.sessions.get(session_id)
        if entry is None or entry.patient_id != patient_id:
            raise AIError(404, 'AI session not found')
        if not (entry.lock.acquire(timeout=22) if wait else entry.lock.acquire(blocking=False)):
            raise AIError(409, 'A session request is already in progress')
        try:
            if self.is_expired(entry):
                entry.worker.close()
                raise AIError(410, 'AI session expired. Start a new session.')
            entry.touched = time.monotonic()
            yield entry
        finally:
            entry.lock.release()

    def frame(self, session_id, patient_id, raw):
        with self.owned(session_id, patient_id) as entry:
            return self.frame_locked(entry, raw)

    def frame_locked(self, entry, raw):
        """Caller holds entry.lock, including while accepting the bounded HTTP body."""
        if entry.worker.closed or entry.summary is not None:
            raise AIError(409, 'Session already ended')
        now = time.monotonic()
        if now - entry.last_frame < 0.05:
            raise AIError(429, 'Maximum frame rate is 20 frames per second')
        if not raw or len(raw) > MAX_FRAME_BYTES:
            raise AIError(413, 'Frame must be at most 256 KiB')
        entry.last_frame = now
        result = entry.worker.call(dict(op='frame', jpeg=base64.b64encode(raw).decode(), timestamp=now-entry.created))
        entry.latest = result
        return result

    def discard(self, session_id, patient_id):
        with self.owned(session_id, patient_id, wait=True) as entry:
            entry.worker.close()
            with self.lock:
                self.sessions.pop(session_id, None)
        return {'discarded': True}

    def live(self, patient_id):
        with self.lock:
            entries = [s for s in self.sessions.values() if s.patient_id == patient_id and not s.worker.closed and not s.prescription.get('self_selected')]
            if not entries:
                return {'active': False, 'measurement': None}
            entry = max(entries, key=lambda s: s.created)
            age = time.monotonic() - entry.last_frame if entry.last_frame else None
            # Never display stale angles as current measurements.
            return {'active': True, 'session_id': entry.id, 'age_seconds': age,
                    'measurement': {k: v for k, v in entry.latest.items() if k != 'landmarks'} if age is not None and age < 3 else None}

    def reap(self):
        with self.lock:
            for key, entry in list(self.sessions.items()):
                if not self.is_expired(entry):
                    continue
                if entry.lock.acquire(blocking=False):
                    try:
                        entry.worker.close()
                        log.warning(
                            'Removing AI session %s: phase=%s idle=%.1fs',
                            key[:8], entry.latest.get('phase'),
                            time.monotonic() - entry.touched,
                        )
                        self.sessions.pop(key, None)
                    finally:
                        entry.lock.release()

    def _reaper(self):
        while not self.stop.wait(5):
            self.reap()

    def shutdown(self):
        self.stop.set()
        with self.lock:
            entries = list(self.sessions.values())
            self.sessions.clear()
        for entry in entries:
            with entry.lock:
                entry.worker.close()


adapter = AIAdapter()
