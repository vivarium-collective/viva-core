"""Shared recorded-evidence contract and read-only readers.

This is a domain projection of the canonical workspace, not a second run
registry. The Workbench owns import/publishing; local and hosted tools share
this reader and the same standard study-owned SQLite histories. No UI,
worker, HTTP server or Workbench dependency.
"""
from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from viva_core.workspace_paths import WorkspacePaths
from viva_core.study_spec_io import read_spec_yaml_cached

FORMAT = "viva-recorded-investigation/v1"
SLUG = "recorded_evidence.json"


def _slug(value):
    import re
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value):
        raise ValueError(f"Invalid identifier: {value!r}")
    return value


def _json(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def read_recorded_evidence(ws_root, investigation):
    """Return the recorded evidence, not a recomputed engine closure."""
    from viva_core.workspace_paths import WorkspacePaths
    d = WorkspacePaths.load(Path(ws_root)).investigations / _slug(investigation)
    p = _inside(Path(ws_root).resolve(), d / SLUG)
    if not p.is_file():
        return None
    value = json.loads(p.read_text(encoding="utf-8"))
    if value.get("format") != FORMAT or value.get("investigation") != investigation:
        raise ValueError("Invalid recorded evidence")
    return value


def validate_bundle(bundle):
    """Reject ambiguous ownership, duplicates, nonfinite values and bad clocks."""
    if bundle.get("format") != FORMAT:
        raise ValueError("Unsupported recorded-investigation format")
    inv = _slug(bundle["investigation"]["name"])
    names = [_slug(study["name"]) for study in bundle["studies"]]
    if len(set(names)) != len(names) or set(names) != set(bundle["investigation"]["members"]):
        raise ValueError("Study membership must be unique and exhaustive")
    ids = set()
    for r in bundle["runs"]:
        rid = _slug(r["run_id"])
        if rid in ids or r["study"] not in names:
            raise ValueError("Duplicate run ID or unknown study")
        ids.add(rid)
        steps = [row["step"] for row in r["samples"]]
        if (not steps or not all(type(t) is int and t >= 0 for t in steps)
                or steps != sorted(set(steps))):
            raise ValueError("Run samples must have unique ordered integer steps")
        times = [row["time"] for row in r["samples"]]
        if not all(isinstance(t, (int, float)) and math.isfinite(t) for t in times) or times != sorted(times):
            raise ValueError("Run sample times must be finite and ordered")
        if not all(isinstance(row["state"], dict) for row in r["samples"]):
            raise ValueError("Run sample state must be a mapping")
        if r["provenance"].get("authority") not in {"simulated", "measured"}:
            raise ValueError("Explicit evidence authority required")
    # Fail before writing any files, including NaN in metadata and arrays.
    _json(bundle)
    return inv



def _inside(root, path):
    result = Path(path).resolve()
    if not result.is_relative_to(root):
        raise ValueError("Recorded workspace contains a path outside its root")
    return result


def is_recorded_workspace(root):
    """A marker alone does not authorize live or unmarked workspace exposure."""
    root = Path(root).resolve()
    try:
        spec = read_spec_yaml_cached(_inside(root, root / "workspace.yaml"))
        marker = json.loads(_inside(root, root / "recorded-import.json").read_text())
        return spec.get("recorded_snapshot") is True and marker.get("format") == FORMAT
    except (OSError, ValueError, TypeError, AttributeError):
        return False


class RecordedWorkspace:
    """Bounded read-only projections of explicitly imported evidence.

    The caller chooses/authorizes the workspace root, never an MCP client.
    All database connections are read-only; no cache or artifact is written.
    """
    def __init__(self, root):
        self.root = Path(root).resolve()
        if not is_recorded_workspace(self.root):
            raise ValueError("Only explicitly imported recorded snapshots may be exposed.")
        self.paths = WorkspacePaths.load(self.root)
        self.workspace = read_spec_yaml_cached(self.root / "workspace.yaml").get("name", self.root.name)

    def _inv(self, slug):
        path = _inside(self.root, self.paths.investigations / _slug(slug) / "investigation.yaml")
        spec = read_spec_yaml_cached(path)
        if not spec.get("recorded_snapshot"):
            raise ValueError("Recorded investigation not found")
        evidence = read_recorded_evidence(self.root, slug)
        if evidence is None:
            raise ValueError("Recorded evidence missing")
        return spec, evidence

    def _study(self, slug):
        folder = _inside(self.root, self.paths.study_dir(_slug(slug), must_exist=True))
        spec = read_spec_yaml_cached(_inside(self.root, folder / "study.yaml"))
        if not spec.get("recorded_snapshot"):
            raise ValueError("Recorded study not found")
        owner, _ = self._inv(spec["investigation"])
        if slug not in owner.get("members", []):
            raise ValueError("Study is not a member of the recorded investigation")
        return spec, _inside(self.root, folder / "runs.db")

    def list_investigations(self):
        rows = []
        for path in sorted(_inside(self.root, self.paths.investigations).glob("*/investigation.yaml")):
            slug = path.parent.name
            spec, _ = self._inv(slug)
            rows.append({"slug": slug, **{k: spec.get(k) for k in ("name","title","question","status")}, "verdict": None})
        return {"workspace": self.workspace, "investigations": rows}

    def list_studies(self):
        slugs = sorted({s for i in self.list_investigations()["investigations"]
                       for s in self._inv(i["slug"])[0]["members"]})
        rows = []
        for slug in slugs:
            spec, _ = self._study(slug)
            rows.append({"slug": slug, "title": spec.get("title"), "question": spec.get("question"),
                         "phase": spec.get("phase"), "execution_status": spec.get("execution_status") or spec.get("status"),
                         "verdict": None, "read_only": True})
        return {"workspace": self.workspace, "studies": rows}

    def investigation_detail(self, slug):
        spec, evidence = self._inv(slug)
        return {"slug": slug, "title": spec.get("title"), "question": spec.get("question"),
                "members": spec.get("members", []), "status": spec.get("status"),
                "recorded_evidence": evidence, "read_only": True, "closure": None,
                "note": "Recorded cycle evidence, not a live closure projection."}

    def discovery_status(self, slug):
        _, evidence = self._inv(slug)
        return {"investigation": slug, "read_only": True, "recorded_evidence": evidence,
                "closure": None, "next_action": None, "note": "Archived evidence; not resumable engine state."}

    def _connect(self, db):
        db = _inside(self.root, db)
        conn = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def _run_rows(self, slug):
        _, db = self._study(slug)
        with closing(self._connect(db)) as conn:
            rows = conn.execute("SELECT run_id,label,status,spec_id,n_steps,started_at,completed_at,manifest_json FROM runs_meta ORDER BY started_at DESC,run_id").fetchall()
        out = []
        for r in rows:
            row = dict(r)
            manifest = json.loads(row.pop("manifest_json") or "{}")
            if manifest.get("read_only") is not True or manifest.get("source_run_id") != row["run_id"]:
                raise ValueError("Non-recorded run in recorded snapshot")
            out.append({**row, "study": slug})
        return out

    def list_runs(self, study=""):
        slugs = [study] if study else [s["slug"] for s in self.list_studies()["studies"]]
        return {"runs": [r for s in slugs for r in self._run_rows(s)]}

    def study_detail(self, slug):
        spec, _ = self._study(slug)
        _, evidence = self._inv(spec["investigation"])
        cycle = next((c for c in evidence["cycles"] if c["id"] == spec.get("recorded_evidence_cycle")), None)
        runs = self._run_rows(slug)
        return {"slug": slug, "title": spec.get("title"), "question": spec.get("question"),
                "has_runs": bool(runs), "read_only": True, "recorded_cycle": cycle,
                "execution_status": spec.get("execution_status") or spec.get("status"), "verdict": None,
                "key_metrics": [], "tests": [], "observables": [], "series": {}, "runs": runs,
                "note": "Campaign-level recorded evaluation; fetch_results(run_id) for one trajectory."}

    study_results = study_detail

    def _run(self, run_id):
        _slug(run_id)
        matches = []
        for study in self.list_studies()["studies"]:
            _, db = self._study(study["slug"])
            with closing(self._connect(db)) as conn:
                row = conn.execute("SELECT * FROM runs_meta WHERE run_id=?", (run_id,)).fetchone()
            if row is not None:
                matches.append((db, dict(row)))
        if len(matches) != 1:
            raise ValueError("Run not found or ambiguous run identity")
        db, meta = matches[0]
        manifest = json.loads(meta.get("manifest_json") or "{}")
        if manifest.get("read_only") is not True or manifest.get("source_run_id") != run_id:
            raise ValueError("Run is not recorded evidence")
        return db, meta, manifest

    def _samples(self, run_id):
        db, meta, manifest = self._run(run_id)
        with closing(self._connect(db)) as conn:
            # Read canonical history; do not call a writer/migrator or create a database.
            rows = conn.execute("SELECT step,global_time,state FROM history WHERE simulation_id=? ORDER BY step", (run_id,)).fetchall()
        return meta, manifest, [(r["step"], r["global_time"], json.loads(r["state"])) for r in rows]

    def fetch_results(self, run_id, max_series=16, points=50):
        meta, manifest, rows = self._samples(run_id)
        leaves = [_scalar_leaves(state) for _, _, state in rows]
        paths = sorted(set.intersection(*(set(v) for v in leaves))) if leaves else []
        chosen = _indices(len(rows), min(max(int(points), 2), 200))
        return {"run_id": run_id, "status": meta["status"], "read_only": True,
                "recorded_provenance": manifest["provenance"],
                "observables": [{"path": p, "kind":"scalar"} for p in paths[:200]],
                "time": [rows[i][1] for i in chosen],
                "series": {p: [leaves[i][p] for i in chosen] for p in paths[:min(max(int(max_series),1),32)]}}

    def field_frames(self, run_id, field=None, max_frames=24, stride=1):
        _, _, rows = self._samples(run_id)
        collected = {}
        for step,t,state in rows:
            for path,grid in _field_leaves(state).items():
                if field and not (path == field or path.endswith("." + field)):
                    continue
                rec = collected.setdefault(path, [])
                rec.append((step,t,grid))
        fields = {}
        for path, frames in collected.items():
            indices = list(range(0,len(frames),max(int(stride),1)))
            if indices[-1] != len(frames)-1:
                indices.append(len(frames)-1)
            indices = [indices[i] for i in _indices(len(indices),min(max(int(max_frames),1),64))]
            data = [frames[i] for i in indices]
            ny,nx = len(data[0][2]),len(data[0][2][0])
            if any(len(g)!=ny or any(len(row)!=nx for row in g) for _,_,g in data):
                raise ValueError("Recorded field shape changes within run")
            if ny*nx*len(data)>65536:
                continue
            fields[path] = {"shape":[ny,nx], "steps":[s for s,_,_ in data],
                            "times":[t for _,t,_ in data], "grids":[g for _,_,g in data]}
        return {"run_id": run_id, "fields": fields, "note": "Recorded samples only; one captured frame is a snapshot."}


def _indices(n, limit):
    if n <= limit:
        return list(range(n))
    if limit == 1:
        return [n-1]
    return [round(i*(n-1)/(limit-1)) for i in range(limit)]


def _scalar_leaves(node, prefix=""):
    if isinstance(node, dict):
        return {p:v for k,val in node.items()
                for p,v in _scalar_leaves(val,f"{prefix}.{k}" if prefix else k).items()}
    return {prefix:node} if type(node) in (int,float) and math.isfinite(node) else {}


def _field_leaves(node, prefix=""):
    if isinstance(node, dict):
        return {p:v for k,val in node.items()
                for p,v in _field_leaves(val,f"{prefix}.{k}" if prefix else k).items()}
    if (isinstance(node,list) and node and isinstance(node[0],list) and node[0]
            and all(isinstance(row,list) and len(row)==len(node[0])
                    and all(type(v) in (int,float) and math.isfinite(v) for v in row) for row in node)):
        return {prefix:node}
    return {}
