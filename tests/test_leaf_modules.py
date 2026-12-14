"""Smoke + behaviour for the leaf utility/domain modules migrated in E1a.
These have zero internal lib deps, so they stand alone in viva-core."""
from __future__ import annotations

from pathlib import Path

from viva_core import atomic_io, curated_modules, env_fingerprint, yaml_io


def test_atomic_write_text_is_all_or_nothing(tmp_path: Path):
    p = tmp_path / "sub" / "f.txt"
    p.parent.mkdir()
    atomic_io.atomic_write_text(p, "hello")
    assert p.read_text() == "hello"
    atomic_io.atomic_write_text(p, "world")  # overwrite in place
    assert p.read_text() == "world"
    # no leftover temp files beside it
    assert [x.name for x in p.parent.iterdir()] == ["f.txt"]


def test_yaml_roundtrip(tmp_path: Path):
    doc = {"name": "demo", "n": 3, "items": ["a", "b"]}
    p = tmp_path / "d.yaml"
    yaml_io.atomic_write_yaml(p, doc) if hasattr(yaml_io, "atomic_write_yaml") else p.write_text(
        __import__("yaml").safe_dump(doc)
    )
    assert yaml_io.load_yaml(p) == doc
    assert yaml_io.load_yaml_text("a: 1\nb: [2, 3]\n") == {"a": 1, "b": [2, 3]}


def test_env_id_is_deterministic_for_equal_env():
    env = {"python": "3.12.0", "packages": {"numpy": "2.0.0", "process-bigraph": "1.11.0"}}
    assert env_fingerprint.env_id(env) == env_fingerprint.env_id(dict(env))
    # a different env hashes differently
    other = {**env, "packages": {**env["packages"], "numpy": "2.0.1"}}
    assert env_fingerprint.env_id(other) != env_fingerprint.env_id(env)


def test_curated_modules_registry_is_coherent():
    names = curated_modules.known_names()
    assert isinstance(names, list)
    mods, unknown = curated_modules.resolve(names)
    assert unknown == []  # every known name resolves
    assert len(mods) == len(names)
