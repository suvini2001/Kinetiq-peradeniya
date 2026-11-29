"""Startup configuration regression tests; no actual model or camera required."""
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ai_adapter


def test_explicit_interpreter_is_respected(monkeypatch, tmp_path):
    target = tmp_path / 'missing-python.exe'
    monkeypatch.setenv('AI_PYTHON', str(target))
    assert ai_adapter.resolve_ai_python() == target
    assert ai_adapter.AIAdapter().status()['available'] is False


def test_fallback_to_running_python(monkeypatch, tmp_path):
    monkeypatch.delenv('AI_PYTHON', raising=False)
    monkeypatch.setattr(ai_adapter, 'ROOT', tmp_path)
    assert ai_adapter.resolve_ai_python() == Path(sys.executable).absolute()


def test_failed_probe_can_retry(monkeypatch):
    monkeypatch.setenv('AI_PYTHON', sys.executable)
    attempts = []

    class FakeWorker:
        def __init__(self, python):
            pass

        def call(self, message):
            attempts.append(message)
            if len(attempts) == 1:
                raise RuntimeError('simulated startup failure')
            return {'ready': True}

        def close(self):
            pass

    monkeypatch.setattr(ai_adapter, 'Worker', FakeWorker)
    adapter = ai_adapter.AIAdapter()
    assert adapter.status()['available'] is False
    assert adapter.status()['available'] is True
    assert adapter.status()['available'] is True
    assert len(attempts) == 2
