"""Curated ecosystem modules that install from PyPI alone.

The modules listed here are simulator/engine packages verified to resolve from
PyPI with no git host and no system/native toolchain — so they work in a
restricted sandbox (Claude's *Run code on this computer*), where the hosted
viva-mcp's git-based ``viva:catalog`` install path cannot reach a repo.

Each is an independent process-bigraph package. Installing one makes its processes
and composites importable and runnable in the environment (e.g. to wrap or compose
via ``/viva:model``). Its classes appear in a workspace's ``catalog`` /
``list_simulators`` once that workspace's core imports the package — the registry
reflects the workspace's own ``build_core``, so a bare starter won't list them
until a composite references them.

This is the single source of the known-installable set for both surfaces:

* ``vwb local init --with <keys>`` (``lib/local_init``) installs them into the
  bootstrap venv, and
* the local MCP's ``install_module`` tool (``lib/mcp_server``) installs one into
  the running workspace venv mid-session, gated to exactly this set.

Installing: both surfaces go through :func:`install_command` / :func:`install`, so
every curated install is ``<dist>==<version>`` from PyPI alone, with uv's config
files and source-changing ``UV_*`` environment variables ignored (a ``uv.toml``
or ``[tool.uv.pip]`` in or above the working directory cannot change the index).
Use :func:`install`; a caller that runs the command itself must use both
:func:`install_command` and :func:`install_env`.
The pin covers the curated packages themselves; their dependencies still resolve
to the newest compatible releases.

Adding one: append a :class:`CuratedModule` with ``version`` set to a reviewed
PyPI release. Keep the list PyPI-only — confirm
``uv pip install --dry-run --no-config <dist>==<version>`` resolves against PyPI
with no git/native deps before adding. (``viva-cobra``, ``viva-smoldyn``, ``viva-fenics`` and the
Julia-backed engines do **not** qualify today — they are git-only or need a
native toolchain.)
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

#: The only package index a curated install reads from.
PYPI_INDEX = "https://pypi.org/simple"

#: The only ``UV_*`` environment variables a curated install passes to uv. Every
#: other ``UV_*`` variable is dropped from the child environment: several of them
#: add or replace a package source and survive ``--no-config`` (``UV_INDEX``,
#: ``UV_EXTRA_INDEX_URL``, ``UV_FIND_LINKS``, ``UV_OVERRIDE``, ``UV_CONSTRAINT``,
#: ...), and new ones appear with uv releases. These only tune caching,
#: networking and output, never where packages come from.
KEPT_UV_ENV_VARS: frozenset[str] = frozenset({
    "UV_CACHE_DIR",
    "UV_NO_CACHE",
    "UV_NATIVE_TLS",
    "UV_HTTP_TIMEOUT",
    "UV_HTTP_RETRIES",
    "UV_CONCURRENT_DOWNLOADS",
    "UV_CONCURRENT_BUILDS",
    "UV_CONCURRENT_INSTALLS",
    "UV_LINK_MODE",
    "UV_NO_PROGRESS",
    "UV_OFFLINE",
})


@dataclass(frozen=True)
class CuratedModule:
    """One known PyPI-installable ecosystem module."""

    key: str  #: short handle used by ``--with`` and ``install_module``
    dist: str  #: the PyPI distribution name
    summary: str  #: one line, for listings
    #: the reviewed PyPI release that curated installs pin to (keyword-only, so an
    #: old positional ``CuratedModule(key, dist, summary, heavy)`` call fails loudly)
    version: str = field(kw_only=True)
    heavy: bool = False  #: pulls a large/native wheel (slower install), still PyPI-only


#: The curated, PyPI-only set. Order is the display order.
CURATED_MODULES: tuple[CuratedModule, ...] = (
    CuratedModule(
        "tellurium", "viva-tellurium",
        "ODE / SBML simulation via libRoadRunner", version="0.2.4", heavy=True,
    ),
    CuratedModule(
        "munk", "viva-munk",
        "2D rigid-body physics (pymunk)", version="0.0.8",
    ),
    CuratedModule(
        "cpm", "viva-cpm",
        "Cellular Potts model — lattice cell dynamics", version="0.1.4",
    ),
    CuratedModule(
        "spatio-flux", "spatio-flux",
        "spatial dynamic FBA with diffusing particles", version="1.5.5",
    ),
)


def _index() -> dict[str, CuratedModule]:
    """Lookup by key *and* by dist name — both are accepted wherever a name is taken."""
    idx: dict[str, CuratedModule] = {}
    for m in CURATED_MODULES:
        idx[m.key] = m
        idx[m.dist] = m
    return idx


def known_names() -> list[str]:
    """The accepted handles (keys), sorted — for help text and error messages."""
    return sorted(m.key for m in CURATED_MODULES)


def resolve(names: "list[str] | tuple[str, ...] | None") -> tuple[list[CuratedModule], list[str]]:
    """Map requested names to curated modules, de-duplicated and order-preserving.

    A name may be a key (``cpm``) or a dist (``viva-cpm``); the special name
    ``all`` expands to every curated module. Returns ``(modules, unknown)`` where
    ``unknown`` lists names that matched nothing (the caller decides whether that
    is an error)."""
    idx = _index()
    out: list[CuratedModule] = []
    unknown: list[str] = []
    seen: set[str] = set()
    for raw in names or []:
        name = str(raw).strip()
        if not name:
            continue
        if name.lower() == "all":
            for m in CURATED_MODULES:
                if m.key not in seen:
                    seen.add(m.key)
                    out.append(m)
            continue
        found = idx.get(name)
        if found is None:
            unknown.append(name)
        elif found.key not in seen:
            seen.add(found.key)
            out.append(found)
    return out, unknown


def as_dicts() -> list[dict]:
    """The curated set as plain dicts, for the MCP catalog and ``--list-modules``."""
    return [
        {"key": m.key, "dist": m.dist, "version": m.version, "summary": m.summary, "heavy": m.heavy}
        for m in CURATED_MODULES
    ]


def requirement(module: CuratedModule) -> str:
    """The pinned requirement a curated install uses: ``<dist>==<version>``."""
    return f"{module.dist}=={module.version}"


def install_command(modules: Iterable[CuratedModule], python: str) -> list[str]:
    """The exact ``uv pip install`` argv for ``modules`` into the ``python`` interpreter.

    ``--no-config`` ignores every uv config file (``uv.toml``, ``pyproject.toml``
    ``[tool.uv]``, in the working directory or any parent, and the user/system
    ones); ``--default-index`` names PyPI explicitly; each module is pinned to its
    reviewed version. The command alone is not enough: uv still reads source
    settings from ``UV_*`` environment variables, so run it with
    :func:`install_env` (as :func:`install` does). Raises ``ValueError`` when
    ``modules`` is empty."""
    reqs = [requirement(m) for m in modules]
    if not reqs:
        raise ValueError("no curated modules to install")
    return [
        "uv", "pip", "install", "--no-config", "--default-index", PYPI_INDEX,
        "--python", str(python), *reqs,
    ]


def install_env(environ: "Mapping[str, str] | None" = None) -> dict[str, str]:
    """``environ`` (default: ``os.environ``) without any ``UV_*`` variable outside
    :data:`KEPT_UV_ENV_VARS`."""
    src = os.environ if environ is None else environ
    return {k: v for k, v in src.items() if not k.startswith("UV_") or k in KEPT_UV_ENV_VARS}


def install(
    modules: Iterable[CuratedModule],
    python: str,
    *,
    timeout: "float | None" = None,
    dry_run: bool = False,
    capture_output: bool = True,
) -> "subprocess.CompletedProcess[str]":
    """Install ``modules`` into ``python`` with :func:`install_command`.

    Runs from a fresh empty temporary directory (so nothing in the caller's
    working directory is read) with :func:`install_env`. ``dry_run`` adds uv's
    ``--dry-run``. Returns the completed process; raises
    ``subprocess.TimeoutExpired`` on timeout and ``FileNotFoundError`` when uv is
    not on PATH."""
    cmd = install_command(modules, python)
    if dry_run:
        cmd.append("--dry-run")
    with tempfile.TemporaryDirectory(prefix="viva-curated-install-") as cwd:
        return subprocess.run(
            cmd, cwd=cwd, env=install_env(), capture_output=capture_output,
            text=True, timeout=timeout, check=False,
        )
