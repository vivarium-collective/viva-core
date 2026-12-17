"""Curated installs: pinned to a reviewed version, from PyPI only.

The live tests dry-run uv against a workspace whose ``uv.toml`` / ``pyproject.toml``
and environment all point at a dead local index (127.0.0.1:9). A control run
without the helper shows that setup does redirect uv; the helper's run must not.
"""
from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from viva_core import curated_modules as cm

DEAD_INDEX = "http://127.0.0.1:9/simple"
DEAD_WHEEL = "http://127.0.0.1:9/viva_munk-0.0.8-py3-none-any.whl"
#: Source-changing uv variables, listed here independently of the module.
INDEX_VARS = ("UV_INDEX", "UV_INDEX_URL", "UV_DEFAULT_INDEX", "UV_EXTRA_INDEX_URL", "UV_FIND_LINKS")
FILE_VARS = ("UV_OVERRIDE", "UV_CONSTRAINT", "UV_BUILD_CONSTRAINT")


def _pypi_reachable() -> bool:
    try:
        socket.create_connection(("pypi.org", 443), timeout=5).close()
        return True
    except OSError:
        return False


def test_every_module_pins_a_concrete_version():
    for m in cm.CURATED_MODULES:
        assert re.fullmatch(r"\d+(\.\d+)*", m.version), m
        assert cm.requirement(m) == f"{m.dist}=={m.version}"
    assert all("version" in d for d in cm.as_dicts())


def test_install_command_is_exact():
    mods, _ = cm.resolve(["munk", "cpm"])
    assert cm.install_command(mods, "/venv/bin/python") == [
        "uv", "pip", "install", "--no-config",
        "--default-index", "https://pypi.org/simple",
        "--python", "/venv/bin/python",
        f"viva-munk=={mods[0].version}", f"viva-cpm=={mods[1].version}",
    ]


def test_install_command_all_names_every_module():
    mods, _ = cm.resolve(["all"])
    argv = cm.install_command(mods, "py")
    assert argv[-len(cm.CURATED_MODULES):] == [cm.requirement(m) for m in cm.CURATED_MODULES]


def test_install_command_refuses_nothing_to_install():
    with pytest.raises(ValueError):
        cm.install_command([], "py")


def test_install_env_drops_source_variables_and_keeps_the_rest():
    env = {v: DEAD_INDEX for v in INDEX_VARS + FILE_VARS + ("UV_SOME_FUTURE_SETTING",)}
    env.update(PATH="/bin", HOME="/h", UV_CACHE_DIR="/c", UV_NATIVE_TLS="1")
    assert cm.install_env(env) == {"PATH": "/bin", "HOME": "/h", "UV_CACHE_DIR": "/c", "UV_NATIVE_TLS": "1"}


def test_curated_module_version_is_keyword_only():
    with pytest.raises(TypeError):
        cm.CuratedModule("k", "d", "s", True)  # old positional heavy


def _redirecting_workspace(root: Path) -> Path:
    ws = root / "ws"
    ws.mkdir()
    (ws / "uv.toml").write_text(f'index-url = "{DEAD_INDEX}"\n')
    (ws / "pyproject.toml").write_text(
        f'[project]\nname = "ws"\nversion = "0"\n\n[tool.uv.pip]\nextra-index-url = ["{DEAD_INDEX}"]\n'
    )
    return ws


@pytest.fixture
def redirecting(tmp_path, monkeypatch):
    """cwd = a workspace with redirecting uv config; every index env var redirected;
    HOME and uv's cache kept under tmp_path."""
    if shutil.which("uv") is None:
        pytest.skip("uv is not on PATH")
    if not _pypi_reachable():
        pytest.skip("pypi.org is not reachable")
    ws = _redirecting_workspace(tmp_path)
    (tmp_path / "redirect-reqs.txt").write_text(f"viva-munk @ {DEAD_WHEEL}\n")
    monkeypatch.chdir(ws)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    # a user-level uv.toml too: the empty working directory does not stop that one
    user_cfg = tmp_path / "xdg" / "uv"
    user_cfg.mkdir(parents=True)
    (user_cfg / "uv.toml").write_text(f'index-url = "{DEAD_INDEX}"\n')
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    for v in INDEX_VARS:
        monkeypatch.setenv(v, DEAD_INDEX)
    for v in FILE_VARS:
        monkeypatch.setenv(v, str(tmp_path / "redirect-reqs.txt"))
    return ws


def test_control_the_redirecting_setup_does_redirect_plain_uv(redirecting):
    # Proves the next test can fail: plain `uv pip install` from this cwd and env
    # tries the dead index / dead wheel URL.
    proc = subprocess.run(
        ["uv", "pip", "install", "--dry-run", "--python", sys.executable, "viva-munk"],
        cwd=redirecting, env=dict(os.environ), capture_output=True, text=True, timeout=300,
    )
    assert "127.0.0.1" in proc.stdout + proc.stderr


def test_install_ignores_workspace_config_and_index_env(redirecting):
    mods, _ = cm.resolve(["munk"])
    proc = cm.install(mods, sys.executable, dry_run=True, timeout=300)
    out = proc.stdout + proc.stderr
    assert "127.0.0.1" not in out
    assert proc.returncode == 0, out
    assert f"viva-munk=={mods[0].version}" in out


def test_no_config_alone_ignores_the_workspace_files(redirecting, monkeypatch):
    # The command line by itself (run from the redirecting cwd, no neutral directory)
    # already ignores the workspace's uv.toml and [tool.uv.pip].
    for v in INDEX_VARS + FILE_VARS:
        monkeypatch.delenv(v)
    mods, _ = cm.resolve(["munk"])
    proc = subprocess.run(
        cm.install_command(mods, sys.executable) + ["--dry-run"],
        cwd=redirecting, env=dict(os.environ), capture_output=True, text=True, timeout=300,
    )
    out = proc.stdout + proc.stderr
    assert "127.0.0.1" not in out
    assert proc.returncode == 0, out


@pytest.mark.parametrize("var", ["UV_EXTRA_INDEX_URL", "UV_OVERRIDE"])
def test_control_the_command_alone_still_reads_uv_env(redirecting, monkeypatch, var):
    # Proves install_env is load-bearing: with only `var` left set, the exact command
    # line (no install_env) still reaches 127.0.0.1, so install() must strip it.
    for v in INDEX_VARS + FILE_VARS:
        if v != var:
            monkeypatch.delenv(v)
    mods, _ = cm.resolve(["munk"])
    proc = subprocess.run(
        cm.install_command(mods, sys.executable) + ["--dry-run"],
        cwd=redirecting, env=dict(os.environ), capture_output=True, text=True, timeout=300,
    )
    assert "127.0.0.1" in proc.stdout + proc.stderr


def test_control_a_user_level_config_redirects_plain_uv(redirecting, tmp_path, monkeypatch):
    # Proves --no-config is load-bearing beyond the working directory: from an empty
    # directory, with no uv variables, plain uv still reads the user-level uv.toml.
    for v in INDEX_VARS + FILE_VARS:
        monkeypatch.delenv(v)
    neutral = tmp_path / "neutral"
    neutral.mkdir()
    proc = subprocess.run(
        ["uv", "pip", "install", "--dry-run", "--python", sys.executable, "viva-munk"],
        cwd=neutral, env=dict(os.environ), capture_output=True, text=True, timeout=300,
    )
    assert "127.0.0.1" in proc.stdout + proc.stderr
