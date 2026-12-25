"""Versioned connector capabilities, distinct from individual run data tags.

The host reports what it actually bound, not which libraries happen to import.
An archived snapshot cannot execute or resume a discovery cycle.
"""
from __future__ import annotations
from viva_core.recorded_investigation import is_recorded_workspace


def capability_report(*, backend, recorded_root=None, experiment_executor=None,
                      compose_submission=False, live_workspace=False):
    recorded = recorded_root is not None and is_recorded_workspace(recorded_root)
    execute = (not recorded and experiment_executor is not None
               and callable(getattr(experiment_executor, "execute_experiment_plan", None)))
    return {"version": 1, "backend": backend, "recorded_readback": recorded,
            "live_discovery_resume": bool(live_workspace and not recorded),
            "compose_submission": bool(compose_submission),
            "planned_experiment_execution": execute,
            "native_execution": bool(execute and getattr(experiment_executor, "native_execution", False))}
