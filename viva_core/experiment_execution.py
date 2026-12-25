"""Optional canonical-plan execution extension of the Executor seam.

Only a host-bound executor may interpret a plan. The engine owns planning;
this boundary refuses incomplete, duplicate, reused or unreserved work and
checks that exactly the planned replicates returned. It never loads a caller's
code, chooses a native library, spawns a subprocess or interprets evidence.
"""
from __future__ import annotations
import json
from typing import Protocol, Any
from viva_core.recorded_investigation import is_recorded_workspace


class ExperimentExecutor(Protocol):
    native_execution: bool
    def execute_experiment_plan(self, workspace: Any, planned: dict) -> list[dict]: ...


def _key(spec_id, rep):
    return spec_id, json.dumps(rep, sort_keys=True, allow_nan=False)


def reserved_keys(planned, *, max_runs=256):
    # Canonical planner is the authority; no duplicate planner in viva-core.
    from discovery_engine.phases.experiment_plan import canonical_run_spec
    allocation = planned["allocation"]
    if (not planned["validation"]["complete"] or planned.get("stop") or allocation.get("partial")
            or allocation.get("reused") or allocation.get("already_complete")):
        raise ValueError("Only complete, fresh reserved experiment plans may be dispatched")
    originals = {s["spec_id"]: s for s in planned["specs"]}
    if (len(originals) != len(planned["specs"])
            or {s["spec_id"] for s in allocation["reserved"]} != set(originals)):
        raise ValueError("A complete plan must reserve every canonical specification")
    keys = []
    for spec in allocation["reserved"]:
        if canonical_run_spec(spec)["spec_id"] != spec["spec_id"] or spec["spec_id"] not in originals:
            raise ValueError("Unrecognized canonical experiment specification")
        original = originals[spec["spec_id"]]
        if any(spec.get(k) != original.get(k) for k in ("model","intervention","initial_state","protocol","horizon","solver","measure","role","prediction_refs","replicates")):
            raise ValueError("Reserved experiment differs from the canonical specification")
        keys.extend(_key(spec["spec_id"], rep) for rep in spec.get("replicates") or [None])
    if not keys or len(keys) != len(set(keys)) or len(keys)>max_runs:
        raise ValueError("Empty, duplicate or over-limit reserved experiment plan")
    return set(keys)


def execute_reserved_plan(workspace, planned, executor: ExperimentExecutor, *, max_runs=256):
    if is_recorded_workspace(workspace):
        raise ValueError("Recorded snapshots cannot execute")
    keys = reserved_keys(planned, max_runs=max_runs)
    rows = executor.execute_experiment_plan(workspace, planned)
    returned = [_key(r["spec_id"],r.get("replicate")) for r in rows]
    if len(returned)!=len(keys) or set(returned)!=keys:
        raise ValueError("Executor did not return exactly the reserved experiment replicates")
    if len({r["record_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate evidence identities")
    return rows


def register_experiment_tool(mcp, workspace, executor, *, max_runs=256):
    """Register only for a trusted host-bound executor, not on public archives."""
    if is_recorded_workspace(workspace):
        raise ValueError("Cannot bind an executor to a recorded snapshot")
    @mcp.tool(annotations={"readOnlyHint":False,"destructiveHint":False,"idempotentHint":False})
    def execute_experiment_plan(plan: dict) -> dict:
        """Execute a complete canonical discovery plan using this host's explicitly bound executor."""
        return {"records": execute_reserved_plan(workspace,plan,executor,max_runs=max_runs)}
    return execute_experiment_plan
