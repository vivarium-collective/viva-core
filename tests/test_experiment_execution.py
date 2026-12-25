import copy
import pytest
from viva_core.experiment_execution import execute_reserved_plan, reserved_keys


@pytest.fixture
def plan():
    # The newer planner must be installed; this optional seam is not used by
    # releases prior to the canonical budget planner.
    ep=pytest.importorskip("discovery_engine.phases.experiment_plan")
    reqs=[{"model":"m","intervention":v,"initial_state":{"x":0},"protocol":"p","horizon":1,
            "solver":"native","measure":"x","role":"candidate_prediction","seed":1,"prediction_ref":"pred"}
           for v in ({},{"x":1})]
    return ep.plan_experiments(reqs,study_spec={"baseline":[{"params":{"x":0}}],"observables":["x"]},budget=4)


class Executor:
    native_execution=True
    def execute_experiment_plan(self,workspace,planned):
        return [{"spec_id":s["spec_id"],"replicate":rep,"record_id":f"{s['spec_id']}:{rep}"}
                for s in planned["allocation"]["reserved"] for rep in s["replicates"]]


def test_experiment_round_trip(plan,tmp_path):
    rows=execute_reserved_plan(tmp_path,plan,Executor())
    assert len(rows)==2
    bad=copy.deepcopy(plan)
    bad["allocation"]["reserved"][0]["replicates"]=[{"seed":42}]
    with pytest.raises(ValueError): reserved_keys(bad)
    bad=copy.deepcopy(plan);bad["allocation"]["partial"]=True
    with pytest.raises(ValueError): reserved_keys(bad)


def test_bad_return(plan,tmp_path):
    class Incomplete(Executor):
        def execute_experiment_plan(self,workspace,planned): return []
    with pytest.raises(ValueError,match="exactly"): execute_reserved_plan(tmp_path,plan,Incomplete())
