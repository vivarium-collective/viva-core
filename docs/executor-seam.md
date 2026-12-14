# The executor seam — E1c phase 2

Status: design · 2026-12-14

## The problem

The self-contained domain modules have all migrated to viva-core (62 modules). What's left
on the connector's critical path — `composite_lookup`, `observables_views`,
`simulations_index`, and the connector's own run tools (`mcp_server`/`mcp_study`) — is blocked
not by missing *dependencies* (viva-core now carries the framework + engine) but by a
**coupling to the workbench's run-execution layer**. Two concrete edges:

1. **Workspace-env introspection.** `composite_lookup` and `observables_views` call
   ```python
   from vivarium_workbench.lib.env_worker_pool import get_pool
   r = get_pool().call(ws_root, "discover_composites")   # also registry_catalog, composites_full …
   ```
   The *env-worker pool* runs a "catalog-class" method inside the **workspace's own Python
   interpreter** (a warm, process-isolated worker), because resolving a composite needs the
   workspace's packages, not viva-core's. It raises `EnvWorkerUnavailable` when no worker can be had.

2. **Run execution.** The connector's run tools (`mcp_study.tool_run_study` →
   `cli_runs.run_study` → a detached `run-composite` subprocess) spawn and manage simulation
   runs — `cli_runs.run_study` / `run_composite` / `run_process` / `rerun`.

Both are **serving / run-execution** concerns (the env-worker pool, provisioning, the detached
subprocess model, the warm fast-path) that must **stay in vivarium-workbench**. viva-core must
not spawn processes or manage a worker pool. So the domain modules + connector can only move
once they talk to this layer through an **injected interface**, not by importing it.

## The seam: an `Executor` protocol in viva-core

viva-core defines a small protocol capturing exactly the operations the domain modules use —
nothing about *how* they're run:

```python
# viva_core/executor.py
from typing import Any, Protocol, Optional

class ExecutorUnavailable(RuntimeError):
    """No executor can service this call (the viva-core-side successor to EnvWorkerUnavailable)."""

class Executor(Protocol):
    # Workspace-env introspection (catalog-class): discover_composites, registry_catalog,
    # composites_full, … — run in the workspace's own environment, result marshalled to JSON-able.
    def call(self, workspace, method: str, params: "dict | None" = None) -> Any: ...

    # Run execution (job-class) — the connector's run tools. Signatures mirror today's cli_runs.
    def run_study(self, workspace, study, *, variant=None, steps=None, params=None, **kw) -> "tuple[dict, int]": ...
    def run_composite(self, workspace, spec_id, *, steps=5, emit_paths=None, params=None, **kw) -> "tuple[dict, int]": ...
    def run_process(self, workspace, address, *, config=None) -> "tuple[dict, int]": ...
    def rerun(self, workspace, run_id, *, steps=None, params=None, detach=False) -> "tuple[dict, int]": ...
```

### Binding (host sets it once, like `_root`)

A contextvar-backed current executor, matching the existing `_root` workspace-root pattern:

```python
# viva_core/executor.py (cont.)
import contextvars
_current: contextvars.ContextVar["Executor | None"] = contextvars.ContextVar("viva_core_executor", default=None)

def set_executor(ex: "Executor") -> None: _current.set(ex)
def current() -> "Executor":
    ex = _current.get()
    if ex is None:
        raise ExecutorUnavailable("no executor bound — the host (workbench / viva-mcp) must set_executor() at startup")
    return ex
```

Domain modules change `get_pool().call(ws, "discover_composites")` →
`viva_core.executor.current().call(ws, "discover_composites")`, and catch `ExecutorUnavailable`
where they catch `EnvWorkerUnavailable` today. **No other logic changes.**

## The two implementations

**`LocalExecutor` — stays in vivarium-workbench.** A thin adapter over the existing machinery,
so the local path is byte-for-byte unchanged:
```python
class LocalExecutor:                         # vivarium_workbench/lib/local_executor.py
    def call(self, ws, method, params=None):  return env_worker_pool.get_pool().call(ws, method, params)
    def run_study(self, ws, study, **kw):     return cli_runs.run_study(ws, study, **kw)
    def run_composite(self, ws, spec_id, **kw): return cli_runs.run_composite(ws, spec_id, **kw)
    def run_process(self, ws, address, **kw): return cli_runs.run_process(ws, address, **kw)
    def rerun(self, ws, run_id, **kw):        return cli_runs.rerun(ws, run_id, **kw)
```
The workbench calls `viva_core.executor.set_executor(LocalExecutor())` once, at server/CLI/`vwb mcp`
startup (next to `set_workspace_root`). The env-worker pool, provisioning, detached subprocess
model, and the warm fast-path (`composite_test_run_views._try_warm_run`) **all stay here** — they
are `LocalExecutor`'s private implementation.

**`ComposeExecutor` — lives in viva-mcp.** `call`/`run_*` map onto `ComposeSession` /
compose-api HTTP (submit-a-document, poll status, fetch results). viva-mcp calls
`set_executor(ComposeExecutor(session))`. This is what lets the connector's run tools work
**hosted**, against compose-api, with the same tool code.

## What moves vs stays

**Moves to viva-core** (once repointed to `executor.current()`): `composite_lookup`,
`observables_views`, `simulations_index`, `provenance_manifest`, `federation`, and ultimately
`mcp_server`/`mcp_study` (the connector) + the `study_spec` cluster (`study_spec`, `study_charts`,
`rigor_views`, `audit_views`, `audit_grade`, `study_native_gallery`) — their remaining blockers
are these same env-worker edges + each other, which the seam removes.

**Stays in vivarium-workbench** (the serving / run-execution layer): `env_worker_client`,
`env_worker_pool`, `env_worker_provision`, `env_worker_*`, `run_runner`, `run_jobs`,
`run_registry`, `composite_subprocess`, `cli_runs` (as `LocalExecutor`'s backing), the warm
fast-path, plus `api/app.py`, the SPA, `publish.py`/export, and the `*_views`/`*_mutations` HTTP
handlers.

## Migration order

1. **viva-core:** add `viva_core/executor.py` (protocol + contextvar binding + `ExecutorUnavailable`). Release.
2. **workbench:** add `LocalExecutor` + `set_executor(LocalExecutor())` at every entry point
   (`startup.serve_fastapi`, the CLI, `vwb mcp`). No behavior change — tests prove the local path
   is identical. (Belt-and-suspenders: `LocalExecutor.call` can fall back to a direct
   `env_worker_pool` import so a mis-ordered startup degrades, not crashes.)
3. **repoint the edge modules** (`composite_lookup`, `observables_views`, …) from
   `env_worker_pool.get_pool().call` / `cli_runs.run_*` to `viva_core.executor.current()` — one
   mechanical change per call site; catch `ExecutorUnavailable`.
4. **move** those modules + the connector + the `study_spec` cluster to viva-core, batch by batch,
   with the same hybrid shims.
5. **viva-mcp:** implement `ComposeExecutor` + `set_executor` → the connector's read **and run**
   tools light up hosted. This is the convergence end-state (one connector, two executors).

## Guardrails

- The local path must be **behaviourally identical** — `LocalExecutor` only forwards; the
  env-worker/subprocess/warm machinery is untouched. The existing run/catalog test suites are the
  proof.
- `ExecutorUnavailable` replaces `EnvWorkerUnavailable` at the viva-core boundary; the workbench's
  `EnvWorkerUnavailable` stays internal to `env_worker_*` and is translated by `LocalExecutor`.
- Keep the anti-circular guard green: viva-core's executor protocol imports **nothing** from
  vivarium_workbench; the binding flows the other way (host → viva-core).
- One executor per host process, set once at startup (contextvar, so tests can override it per-case
  — mirroring how `_root` / `env_fingerprint.env_id` are overridden today).
