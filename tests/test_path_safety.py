"""path_safety is security-sensitive (keeps request-derived names + file refs inside
the workspace). Its guard must survive the move to viva-core intact."""
from __future__ import annotations

from pathlib import Path

import pytest

from viva_core.errors import APIError
from viva_core.path_safety import is_plain_name, plain_name, resolve_inside


def test_plain_name_accepts_simple_and_rejects_traversal():
    assert plain_name("monod_kinetics") == "monod_kinetics"
    assert is_plain_name("a-b_c.1")
    for bad in ("../escape", "a/b", "/abs", "..", "a\x00b"):
        assert not is_plain_name(bad)
        with pytest.raises(APIError):
            plain_name(bad)


def test_resolve_inside_blocks_escape(tmp_path: Path):
    root = tmp_path / "ws"
    (root / "studies").mkdir(parents=True)
    inside = resolve_inside(root, "studies/demo.yaml")
    assert str(inside).startswith(str(root))
    for bad in ("../../etc/passwd", "/etc/passwd", "studies/../../x"):
        with pytest.raises(APIError):
            resolve_inside(root, bad)
