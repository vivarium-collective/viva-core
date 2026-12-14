"""The executor seam: binding, current(), unavailable, forwarding, restore."""
from __future__ import annotations

import pytest

from viva_core import executor as ex


@pytest.fixture(autouse=True)
def _restore():
    prev = ex.set_executor(None)
    prevd = ex.set_default_executor(None)
    yield
    ex.set_executor(prev)
    ex.set_default_executor(prevd)


class _Fake:
    def __init__(self): self.calls = []
    def call(self, ws, method, params=None): self.calls.append(("call", ws, method, params)); return {"ok": method}
    def run_study(self, ws, study, **kw): self.calls.append(("run_study", study, kw)); return ({"study": study}, 200)
    def run_composite(self, ws, spec_id, **kw): return ({"spec": spec_id}, 200)
    def run_process(self, ws, address, **kw): return ({"addr": address}, 200)
    def rerun(self, ws, run_id, **kw): return ({"run": run_id}, 200)


def test_unbound_raises():
    assert not ex.has_executor()
    with pytest.raises(ex.ExecutorUnavailable):
        ex.current()


def test_bind_and_forward():
    f = _Fake()
    prev = ex.set_executor(f)
    assert prev is None
    assert ex.has_executor()
    assert ex.current() is f
    assert ex.current().call("ws", "discover_composites") == {"ok": "discover_composites"}
    assert ex.current().run_study("ws", "s1", steps=20) == ({"study": "s1"}, 200)
    assert ("call", "ws", "discover_composites", None) in f.calls


def test_set_returns_previous_for_restore():
    a, b = _Fake(), _Fake()
    assert ex.set_executor(a) is None
    assert ex.set_executor(b) is a
    assert ex.current() is b


def test_protocol_is_runtime_checkable():
    assert isinstance(_Fake(), ex.Executor)
    assert not isinstance(object(), ex.Executor)


def test_default_executor_is_used_when_no_context_binding():
    f = _Fake()
    assert ex.set_default_executor(f) is None
    assert ex.has_executor()
    assert ex.current() is f


def test_context_binding_takes_precedence_over_default():
    default, override = _Fake(), _Fake()
    ex.set_default_executor(default)
    ex.set_executor(override)
    assert ex.current() is override
    ex.set_executor(None)          # clear the context override
    assert ex.current() is default  # falls back to the process default


def test_unbound_with_no_default_raises():
    assert not ex.has_executor()
    with pytest.raises(ex.ExecutorUnavailable):
        ex.current()
