"""Execution-axis derivation: a stale authored ``execution_status: planned``
must not mask run evidence (the "it ran but still says Planned" bug)."""
from viva_core.study_ontology import derive_execution_status, two_axis_node_fields


def test_authored_planned_defers_to_run_evidence():
    # A study scaffolded with execution_status: planned that has since RUN
    # (recorded findings + an Accepted confidence) must read 'completed', not the
    # stale authored 'planned' — the evidence wins over a weak authored value.
    spec = {
        "execution_status": "planned",   # stale scaffold-time value
        "status": "draft",
        "confidence": "Accepted",
        "findings": [{"id": "f1"}],
    }
    assert derive_execution_status(spec) == "completed"
    assert two_axis_node_fields(spec)["execution_status"] == "completed"


def test_genuinely_planned_study_stays_planned():
    # No runs, no findings, no evidence of execution → still 'planned'.
    assert derive_execution_status({"execution_status": "planned", "status": "draft"}) == "planned"
    assert derive_execution_status({"status": "draft"}) == "planned"


def test_gate_and_evaluation_evidence_imply_completed():
    assert derive_execution_status({"execution_status": "planned", "gate_status": "passed"}) == "completed"
    assert derive_execution_status(
        {"execution_status": "planned", "simulation_status": "ran", "evaluation_status": "evaluated"}
    ) == "completed"


def test_meaningful_authored_values_still_win():
    # A non-weak authored value the human set is authoritative and is NOT
    # overridden by (or downgraded from) the evidence cascade.
    assert derive_execution_status({"execution_status": "running", "findings": [{"id": "f"}]}) == "running"
    assert derive_execution_status({"execution_status": "completed"}) == "completed"
    assert derive_execution_status({"execution_status": "proposed"}) == "proposed"
    assert derive_execution_status({"execution_status": "failed"}) == "failed"
