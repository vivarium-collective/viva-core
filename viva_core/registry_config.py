"""Pure parsing of a workspace's ``dashboard.registry`` config (the display
allow-list + the catalog-modules override).

All functions read only the ``workspace.yaml`` data dict — no env worker, no I/O,
no process registry — so they live in viva-core and are shared by the workbench's
``registry`` / ``catalog`` filters and by ``composite_lookup.filter_composites``.
Names keep their leading underscore (and the workbench ``registry`` module
re-exports them) so existing call sites are unchanged.
"""
from __future__ import annotations


def _dashboard_config(ws_data: "dict | None") -> dict:
    """Return the ``dashboard:`` block from workspace.yaml as a dict (or {}).

    The block is the single source for per-workspace dashboard customization::

        dashboard:
          name: "sms-ecoli dashboard"        # header/brand + <title>
          logo: assets/sms-ecoli-logo.png    # workspace-relative logo file
          registry:
            include: [pkg-a, pkg-b]           # display allow-list (by package)

    All keys optional; missing block → {} → current default behavior.
    """
    if not isinstance(ws_data, dict):
        return {}
    dash = ws_data.get("dashboard")
    return dash if isinstance(dash, dict) else {}


def _registry_modules_override(ws_data: "dict | None") -> "list | None":
    """Resolve ``dashboard.registry.modules`` to a list of entries, or ``None``.

    The ``modules`` block is the per-workspace catalog OVERRIDE: when present
    and non-empty it REPLACES pbg's default catalog (unlike ``include``, which
    only filters the default). Each entry is either:

      - a bare string  → the name of an entry in pbg's default catalog whose
        full metadata should be inherited (or a minimal stub if pbg doesn't
        ship it); or
      - a dict         → a custom catalog module that pbg doesn't ship
        (e.g. ``viva-munk``), used verbatim with missing display fields filled.

    Returns ``None`` when unset/not-a-list/empty → caller falls back to the
    default catalog + ``include`` filter (unchanged behavior).
    """
    dash = _dashboard_config(ws_data)
    reg = dash.get("registry")
    if not isinstance(reg, dict):
        return None
    modules = reg.get("modules")
    if not isinstance(modules, list) or not modules:
        return None
    return modules


def _modules_override_pkgs(ws_data: "dict | None") -> "set[str] | None":
    """Normalized top-level package names named by ``dashboard.registry.modules``.

    Used so the process-registry (``/api/registry``) filter shows the SAME set
    as the override catalog even when no explicit ``include`` is present. For a
    string entry the package is the name itself; for a dict entry the ``package``
    field (falling back to the snake_case ``name``). Returns ``None`` when no
    override is configured.
    """
    modules = _registry_modules_override(ws_data)
    if modules is None:
        return None

    def _norm(s) -> str:
        return str(s or "").strip().replace("-", "_").split(".")[0]

    pkgs: "set[str]" = set()
    for entry in modules:
        if isinstance(entry, str):
            n = _norm(entry)
            if n:
                pkgs.add(n)
        elif isinstance(entry, dict):
            pkg = entry.get("package") or entry.get("name")
            n = _norm(pkg)
            if n:
                pkgs.add(n)
    return pkgs or None


def _registry_include_pkgs(ws_data: "dict | None") -> "set[str] | None":
    """Resolve ``dashboard.registry.include`` to a set of normalized top-level
    package names (dashes → underscores), or ``None`` when unset.

    ``None`` means "no filter" (show everything — current behavior); an empty
    list also means no filter (treated as unset, to avoid an accidental
    blank registry).

    When ``dashboard.registry.modules`` (the catalog override) is present but
    no explicit ``include`` is given, the allow-list is DERIVED from the module
    names — so the process-registry class grid stays in sync with the override
    catalog (same set: workspace-self + each declared module).
    """
    dash = _dashboard_config(ws_data)
    reg = dash.get("registry")
    if not isinstance(reg, dict):
        return None
    include = reg.get("include")
    if not isinstance(include, list) or not include:
        # No explicit include: derive from the modules override (if any) so the
        # process registry matches the override catalog. The workspace's own
        # package is always allowed alongside the declared modules.
        derived = _modules_override_pkgs(ws_data)
        if derived is None:
            return None
        slug = str((ws_data or {}).get("name", "") or "").strip().replace("-", "_")
        pkg_path = str((ws_data or {}).get("package_path", "") or "").strip().replace("-", "_")
        for s in (slug, pkg_path):
            if s:
                derived.add(s)
        return derived or None
    pkgs = {
        str(p).strip().replace("-", "_").split(".")[0]
        for p in include
        if str(p).strip()
    }
    return pkgs or None
