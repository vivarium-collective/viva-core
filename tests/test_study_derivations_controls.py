"""Control-aware scoring in study_derivations (#2092).

A negative/diagnostic control is DESIGNED to fail: its FAIL is the desired
behaviour. key_metrics (the Result chips) and run_derived_verdict (the Result
strip) must score it by design, not by raw result.
"""
from __future__ import annotations

from viva_core.study_derivations import key_metrics, run_derived_verdict


def _spec(tests, outcomes):
    return {
        "behavior_tests": tests,
        "runs": [{"run_id": "r", "status": "completed", "canonical": True,
                  "outcomes": outcomes}],
    }


def test_key_metrics_control_fail_is_green():
    spec = _spec(
        [{"name": "acc1"}, {"name": "ctrl", "expected_result": "fail"}],
        {"acc1": {"result": "PASS"}, "ctrl": {"result": "FAIL"}},
    )
    chips = {m["label"]: m["status"] for m in key_metrics(spec)}
    assert chips["acc1"] == "pass"
    assert chips["ctrl"] == "pass"  # behaved as designed → green, not red


def test_key_metrics_control_pass_is_red():
    spec = _spec(
        [{"name": "ctrl", "classification": "diagnostic"}],
        {"ctrl": {"result": "PASS"}},  # did not discriminate
    )
    chips = {m["label"]: m["status"] for m in key_metrics(spec)}
    assert chips["ctrl"] == "fail"


def test_run_derived_verdict_passing_when_only_controls_fail():
    # 2 real passes + a control that failed as designed → passing, not failing.
    spec = _spec(
        [{"name": "a1"}, {"name": "a2"}, {"name": "ctrl", "control": "negative"}],
        {"a1": {"result": "PASS"}, "a2": {"result": "PASS"},
         "ctrl": {"result": "FAIL"}},
    )
    dv = run_derived_verdict(spec)
    assert dv["verdict"] == "passing"
    assert dv["source"] == "run"
    # counts are over EFFECTIVE results: the control's FAIL counts as a PASS.
    assert dv["counts"]["PASS"] == 3
    assert dv["counts"]["FAIL"] == 0


def test_run_derived_verdict_real_failure_still_fails():
    spec = _spec(
        [{"name": "a1"}, {"name": "ctrl", "expected_result": "fail"}],
        {"a1": {"result": "FAIL"}, "ctrl": {"result": "FAIL"}},
    )
    dv = run_derived_verdict(spec)
    assert dv["verdict"] == "failing-bio"
    assert dv["counts"]["FAIL"] == 1  # only the real failure
    assert dv["counts"]["PASS"] == 1  # the behaving control


def test_non_control_study_unchanged():
    spec = _spec(
        [{"name": "a1"}, {"name": "a2"}],
        {"a1": {"result": "PASS"}, "a2": {"result": "FAIL"}},
    )
    dv = run_derived_verdict(spec)
    assert dv["counts"] == {"PASS": 1, "FAIL": 1, "SKIP": 0, "PARTIAL": 0}
    assert {m["label"]: m["status"] for m in key_metrics(spec)} == {
        "a1": "pass", "a2": "fail"}
