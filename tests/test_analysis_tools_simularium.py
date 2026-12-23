"""The trajectory scan is limited to each study's ``viz/`` tree.

A study dir also holds raw run output (``parquet-runs/``, zarr stores), which
can reach hundreds of thousands of files. Walking it on every dashboard request
made the workbench stop responding.
"""
import os
from pathlib import Path

import yaml

from viva_core.analysis_tools_simularium import (
    studies_with_simularium,
    study_trajectories,
)


def _study(ws: Path, slug: str) -> Path:
    if not (ws / "workspace.yaml").is_file():
        (ws / "workspace.yaml").write_text(yaml.safe_dump({"name": "t"}), encoding="utf-8")
    sd = ws / "studies" / slug
    sd.mkdir(parents=True)
    (sd / "study.yaml").write_text(yaml.safe_dump({"name": slug}), encoding="utf-8")
    return sd


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}", encoding="utf-8")
    return path


def test_finds_trajectories_under_viz(tmp_path):
    sd = _study(tmp_path, "a")
    _study(tmp_path, "b")
    _touch(sd / "viz" / "simularium" / "a.simularium")
    assert studies_with_simularium(tmp_path) == [{
        "study": "a",
        "trajectories": [{"name": "a", "url": "/studies/a/viz/simularium/a.simularium"}],
    }]


def test_run_output_outside_viz_is_never_walked(tmp_path, monkeypatch):
    sd = _study(tmp_path, "a")
    _touch(sd / "parquet-runs" / "exp" / "x.simularium")
    _touch(sd / "data" / "y.simularium")
    walked = []
    real_rglob = Path.rglob

    def rglob(self, pattern, *args, **kwargs):
        walked.append(self)
        return real_rglob(self, pattern, *args, **kwargs)

    monkeypatch.setattr(Path, "rglob", rglob)
    assert studies_with_simularium(tmp_path) == []
    assert walked == [sd / "viz"]


def test_study_without_viz_has_no_trajectories(tmp_path):
    assert study_trajectories(_study(tmp_path, "a")) == []


def test_nested_study_newest_first(tmp_path):
    (tmp_path / "workspace.yaml").write_text(yaml.safe_dump({"name": "t"}), encoding="utf-8")
    sd = tmp_path / "investigations" / "inv" / "studies" / "a"
    sd.mkdir(parents=True)
    (sd / "study.yaml").write_text("name: a", encoding="utf-8")
    old = _touch(sd / "viz" / "old.simularium")
    new = _touch(sd / "viz" / "new.simularium")
    os.utime(old, (1, 1))
    os.utime(new, (2, 2))
    assert study_trajectories(sd) == [new, old]
    assert [s["study"] for s in studies_with_simularium(tmp_path)] == ["a"]
