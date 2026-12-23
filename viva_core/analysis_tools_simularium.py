# vivarium_workbench/lib/analysis_tools_simularium.py
"""Discover studies that produced a Simularium trajectory (``*.simularium``),
so the Analysis-tab "Simularium Viewer" tool can offer them.

A trajectory is written by viva-simularium's ``SimulariumAnalysis`` into a
study's ``viz/`` tree during the Evaluate-stage flush, and only that tree is
searched: the rest of a study dir holds raw run output, which can run to
hundreds of thousands of files. Mirrors
``analysis_tools_3d.studies_with_3d_pack``: pure filesystem scan, no registry.
"""
from __future__ import annotations

from pathlib import Path

from viva_core.workspace_paths import WorkspacePaths


def _served_url(ws_root: Path, f: Path) -> str:
    """Workspace-root-relative HTTP path — the catch-all static route serves any
    file under the workspace tree at ``/<path-relative-to-ws_root>``."""
    return "/" + str(f.relative_to(ws_root)).replace("\\", "/")


def study_trajectories(study_dir) -> list[Path]:
    """The ``*.simularium`` files under ``study_dir/viz/``, newest first.

    Use this to ask about one study; :func:`studies_with_simularium` visits
    every study in the workspace."""
    trajs = [t for t in (Path(study_dir) / "viz").rglob("*.simularium")
             if t.is_file()]
    trajs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return trajs


def studies_with_simularium(ws_root) -> list[dict]:
    """``[{study, trajectories: [{name, url}]}]`` for every study that has at
    least one ``*.simularium`` under its ``viz/`` tree. Newest trajectory first within a study."""
    ws_root = Path(ws_root)
    # Enumerate every study dir across studies/ and investigations/<inv>/studies/
    # (nested layout), so a trajectory is found wherever its study lives.
    try:
        study_dirs = sorted(WorkspacePaths.load(ws_root).iter_study_dirs(),
                            key=lambda p: p.name)
    except Exception:  # noqa: BLE001
        sd = ws_root / "studies"
        study_dirs = sorted((p for p in sd.iterdir() if p.is_dir())) if sd.is_dir() else []
    out: list[dict] = []
    for study_dir in study_dirs:
        trajs = study_trajectories(study_dir)
        if not trajs:
            continue
        files = [{"name": t.stem, "url": _served_url(ws_root, t)} for t in trajs]
        out.append({"study": study_dir.name, "trajectories": files})
    return out
