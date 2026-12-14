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


# A per-context override (the _root contextvar pattern), used for tests and any per-request
# binding; and a process-wide default the host registers once. A set contextvar wins over
# the default, so a test can shadow the host executor for one context.
_current: "contextvars.ContextVar[Executor | None]" = contextvars.ContextVar(
    "viva_core_executor", default=None
)
_default: "Executor | None" = None


def set_executor(executor: "Executor | None") -> "Optional[Executor]":
    """Bind a context-scoped executor, overriding the process default. Returns the previous
    context executor so a test can restore it; pass ``None`` to clear the override."""
    prev = _current.get()
    _current.set(executor)
    return prev


def set_default_executor(executor: "Executor | None") -> "Optional[Executor]":
    """Register the process-wide default executor — the host's single executor, set once when
    the host is imported (vivarium-workbench: LocalExecutor; viva-mcp: ComposeExecutor). A
    context-scoped :func:`set_executor` still takes precedence. Returns the previous default."""
    global _default
    prev = _default
    _default = executor
    return prev


def current() -> "Executor":
    """The context executor if one is bound, else the process default, else raise
    :class:`ExecutorUnavailable`."""
    ex = _current.get()
    if ex is None:
        ex = _default
    if ex is None:
        raise ExecutorUnavailable(
            "no executor available — the host (vivarium-workbench / viva-mcp) must register one "
            "via viva_core.executor.set_default_executor(...) at import, or set_executor(...) per context"
        )
    return ex


def has_executor() -> bool:
    """Whether any executor (context override or process default) is available."""
    return _current.get() is not None or _default is not None
