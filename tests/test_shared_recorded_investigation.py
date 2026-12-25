"""The shared contract is tested without importing or installing Workbench."""
import json
import sqlite3
import pytest
import yaml
from viva_core.recorded_investigation import FORMAT, RecordedWorkspace, is_recorded_workspace, validate_bundle
from viva_core.connector_capabilities import capability_report


@pytest.fixture
def archive(tmp_path):
    root=tmp_path/"archive"
    i=root/"investigations"/"inv";s=root/"studies"/"study"
    i.mkdir(parents=True);s.mkdir(parents=True)
    (root/"workspace.yaml").write_text(yaml.safe_dump({"name":"shared","recorded_snapshot":True}))
    (root/"recorded-import.json").write_text(json.dumps({"format":FORMAT}))
    (i/"investigation.yaml").write_text(yaml.safe_dump({"name":"inv","members":["study"],"recorded_snapshot":True}))
    (i/"recorded_evidence.json").write_text(json.dumps({"format":FORMAT,"investigation":"inv","cycles":[{"id":"cycle"}],"run_count":1}))
    (s/"study.yaml").write_text(yaml.safe_dump({"name":"study","investigation":"inv","recorded_snapshot":True,"recorded_evidence_cycle":"cycle"}))
    con=sqlite3.connect(s/"runs.db")
    con.execute("CREATE TABLE runs_meta(run_id TEXT,label TEXT,status TEXT,spec_id TEXT,n_steps INTEGER,started_at REAL,completed_at REAL,manifest_json TEXT)")
    con.execute("INSERT INTO runs_meta VALUES(?,?,?,?,?,?,?,?)",("run1","run","completed","model",2,1,2,json.dumps({"read_only":True,"source_run_id":"run1","provenance":{"authority":"simulated"}})))
    con.execute("CREATE TABLE history(simulation_id TEXT,step INTEGER,global_time REAL,state TEXT)")
    con.executemany("INSERT INTO history VALUES(?,?,?,?)",[("run1",1,1,json.dumps({"x":0.1})),("run1",2,2,json.dumps({"x":0.2,"preview":{"C":[[1,2],[3,4]]}}))])
    con.commit();con.close()
    return root


def test_archive_readback_readonly(archive):
    before={p.relative_to(archive):p.read_bytes() for p in archive.rglob("*") if p.is_file()}
    r=RecordedWorkspace(archive)
    assert r.list_studies()["studies"][0]["slug"]=="study"
    assert r.study_detail("study")["runs"][0]["run_id"]=="run1"
    assert r.discovery_status("inv")["closure"] is None
    assert r.fetch_results("run1")["series"]=={"x":[0.1,0.2]}
    assert r.field_frames("run1","C")["fields"]["preview.C"]["grids"]==[[[1,2],[3,4]]]
    assert capability_report(backend="local",recorded_root=archive,live_workspace=True)["live_discovery_resume"] is False
    after={p.relative_to(archive):p.read_bytes() for p in archive.rglob("*") if p.is_file()}
    assert after==before


def test_refuses_unmarked_and_traversal(archive,tmp_path):
    with pytest.raises(ValueError): RecordedWorkspace(tmp_path)
    with pytest.raises(ValueError): RecordedWorkspace(archive).investigation_detail("../private")
    (archive/"recorded-import.json").write_text("{}")
    assert not is_recorded_workspace(archive)


def test_non_recorded_run_rejected(archive):
    db=archive/"studies/study/runs.db"
    with sqlite3.connect(db) as con:
        con.execute("UPDATE runs_meta SET manifest_json='{}'")
    with pytest.raises(ValueError): RecordedWorkspace(archive).list_runs()
    with pytest.raises(ValueError): RecordedWorkspace(archive).fetch_results("run1")
