"""Study-spec path resolution + cached spec-YAML reading (pure spec-IO).

Extracted from the workbench's study_spec.py: these resolve a study's directory and spec file
(study.yaml / legacy spec.yaml) and read a spec YAML with an mtime-keyed cache. They read only the
workspace layout (via viva_core.workspace_paths) and the filesystem — no rendering, no env worker —
so they live in viva-core, shared by every front-end. The workbench's study_spec re-exports them.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from viva_core.path_safety import plain_name
from viva_core.workspace_paths import WorkspacePaths

_SPEC_YAML_CACHE: "dict[str, tuple[int, dict]]" = {}


def read_spec_yaml_cached(path) -> dict:
    """Parse a spec YAML, cached by (path, mtime_ns); returns a deep copy, ``{}`` on error.

    Use for repeatedly-read, infrequently-written workspace spec files (study.yaml,
    investigation.yaml). NOT for runs.db or anything with a WAL mtime race — this keys on the
    file mtime, which is reliable for plain YAML written via atomic rename but not for a
    live-appended sqlite db."""
    import copy as _copy
    try:
        p = Path(path)
        mtime = p.stat().st_mtime_ns
    except OSError:
        return {}
    key = str(p)
    ent = _SPEC_YAML_CACHE.get(key)
    if ent is None or ent[0] != mtime:
        try:
            parsed = yaml.safe_load(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 — a malformed spec never breaks a read path
            parsed = {}
        if not isinstance(parsed, dict):
            parsed = {}
        ent = (mtime, parsed)
        _SPEC_YAML_CACHE[key] = ent
    return _copy.deepcopy(ent[1])


SLUG_RE = re.compile(r"^[a-z0-9](?:[a-z0-9_-]*[a-z0-9])?$")


def study_dir(ws_root: Path, name: str) -> Path:
    """Resolve a study directory, preferring ``studies/`` over ``investigations/``.

    Uses ``WorkspacePaths.study_dir`` as the primary lookup (handles nested
    ``investigations/<inv>/studies/<slug>/`` layouts), falling back to the flat
    ``studies/<name>/`` dir (when it holds only ``spec.yaml`` so
    ``iter_study_dirs`` skipped it) and finally the legacy
    ``investigations/<name>/`` path.

    Mirrors ``server._study_dir`` parameterised on ``ws_root``.
    """
    name = plain_name(name, "study name")
    wp = WorkspacePaths.load(ws_root)
    try:
        return wp.study_dir(name, must_exist=True)
    except FileNotFoundError:
        pass
    flat_candidate = wp.studies / name
    if flat_candidate.is_dir():
        return flat_candidate
    return wp.investigations / name


def study_spec_file(study_dir_path: Path) -> Path:
    """Resolve a study's spec file given its directory.

    Prefers ``study.yaml`` (v3 convention) when present, falls back to legacy
    ``spec.yaml``. Returns ``study_dir_path / "study.yaml"`` as the not-found
    default so callers' ``is_file()`` checks behave the same as before.

    Mirrors ``server._study_spec_file``.
    """
    study_yaml = study_dir_path / "study.yaml"
    if study_yaml.is_file():
        return study_yaml
    spec_yaml = study_dir_path / "spec.yaml"
    if spec_yaml.is_file():
        return spec_yaml
    return study_yaml


def study_spec_path(ws_root: Path, name: str) -> Path:
    """Resolve a study's spec file: ``study.yaml`` (v3) or ``spec.yaml`` (legacy).

    Mirrors ``server._study_spec_path`` parameterised on ``ws_root``.
    """
    return study_spec_file(study_dir(ws_root, name))
