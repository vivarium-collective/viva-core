"""The executor seam — the single place viva-core reaches the host's run-execution layer.

viva-core computes over workspace + run data, but it must not spawn processes, manage a
worker pool, or know about FastAPI. The operations that DO need the host's runtime — resolving
a composite in the workspace's own Python environment, and running studies/composites — are
captured by one small :class:`Executor` protocol. Domain modules call
``viva_core.executor.current().call(ws, "discover_composites")`` (workspace-env introspection)
or ``.run_study(...)`` / ``.run_composite(...)`` / ``.rerun(...)`` (execution) instead of
importing the workbench's ``env_worker_pool`` / ``cli_runs``.

The host binds a concrete executor **once at startup** via :func:`set_executor`:
- vivarium-workbench binds a ``LocalExecutor`` that forwards to ``env_worker_pool`` + ``cli_runs``
  (all the pool/subprocess/warm-run machinery stays there, as its private implementation);
- viva-mcp binds a ``ComposeExecutor`` over compose-api HTTP.

One connector, two executors = two backends. See ``docs/executor-seam.md``.
"""
from __future__ import annotations

import contextvars
from typing import Any, Optional, Protocol, runtime_checkable


class ExecutorUnavailable(RuntimeError):
    """No executor can service this call — the viva-core-side successor to the workbench's
    ``EnvWorkerUnavailable``. Domain modules catch this where they caught ``EnvWorkerUnavailable``."""


@runtime_checkable
class Executor(Protocol):
    """What viva-core needs from the host's runtime. Signatures mirror today's ``cli_runs`` /
    ``env_worker_pool.WorkerPool.call`` so ``LocalExecutor`` is a pure forwarder."""

    def call(self, workspace: Any, method: str, params: "dict | None" = None) -> Any:
        """Run a catalog-class method (``discover_composites`` / ``registry_catalog`` /
        ``composites_full`` …) in the workspace's own Python environment; return JSON-able data."""
        ...

    def run_study(self, workspace: Any, study: Any, **kwargs: Any) -> "tuple[dict, int]": ...
    def run_composite(self, workspace: Any, spec_id: str, **kwargs: Any) -> "tuple[dict, int]": ...
    def run_process(self, workspace: Any, address: str, **kwargs: Any) -> "tuple[dict, int]": ...
    def rerun(self, workspace: Any, run_id: str, **kwargs: Any) -> "tuple[dict, int]": ...


# A contextvar (the same pattern as _root's workspace root): one executor per host process, set
# once at startup, overridable per-test.
_current: "contextvars.ContextVar[Executor | None]" = contextvars.ContextVar(
    "viva_core_executor", default=None
)


def set_executor(executor: "Executor | None") -> "Optional[Executor]":
    """Bind the current executor (the host calls this once at startup). Returns the previous
    executor so a test can restore it; pass ``None`` to clear."""
    prev = _current.get()
    _current.set(executor)
    return prev


def current() -> "Executor":
    """The bound executor, or raise :class:`ExecutorUnavailable` if the host bound none."""
    ex = _current.get()
    if ex is None:
        raise ExecutorUnavailable(
            "no executor bound — the host (vivarium-workbench / viva-mcp) must call "
            "viva_core.executor.set_executor(...) at startup"
        )
    return ex


def has_executor() -> bool:
    """Whether an executor is bound (for callers that degrade gracefully instead of raising)."""
    return _current.get() is not None
