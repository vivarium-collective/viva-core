"""Guard: every migrated viva_core module imports cleanly (no residual
vivarium_workbench dependency, no missing third-party dep). As modules land in
E1a/E1b/E1c, add them here — a failure means a module was moved without its deps."""
from __future__ import annotations

import importlib

MIGRATED = [
    # E1a leaves
    "study_sections", "atomic_io", "yaml_io", "env_fingerprint", "curated_modules",
    "errors", "agents0", "refusal", "path_safety",
    "result_fingerprint", "study_derivations", "investigation_members", "run_log",
    "environments", "scaffold_yaml",
    # E1c batch 1 — foundational domain modules
    "workspace_paths", "_root", "run_store", "study_ontology",
    # E1c batch 2 — self-contained domain util/migration/helper modules
    "json_serialize", "spec_migration", "spec_norm", "field_migrate", "study_migrate",
    "run_commands", "param_enforcement", "capabilities", "runs_index", "study_kind",
    # E1c batch 3 — more self-contained domain modules
    "active_workspace", "chain_derivation", "composite_audit", "composite_recipes",
    "cycle_cache", "ensemble_config", "git_io", "html_render", "install_errors",
    "node_store", "plan_board", "plotly_cdn", "proc_group", "references_fetch", "run_environment",
    # E1c batch 4 — final self-contained domain modules
    "analysis_provider", "analysis_tools_simularium", "ephemeral_study", "remote_study_map",
    "session_registry", "staging", "structured_resources",
    "suggest_requests", "user_state", "workspace_walk", "workspace_yaml",
    # Dep batch — needs the framework deps (discovery-engine / bigraph-schema / process-bigraph)
    "gate_rigor", "study_seed", "readout_validation", "imports",
    "cycle_proposals_compat", "discovery_surface",
    # E1c phase 2 — executor-seam tier (modules freed by the executor seam move here)
    "frozen", "registry_config", "composite_lookup", "federation", "study_spec_io", "spec_projection", "observables_views",
]


def test_every_migrated_module_imports():
    for name in MIGRATED:
        importlib.import_module(f"viva_core.{name}")


def test_no_module_imports_vivarium_workbench():
    import pathlib
    pkg = pathlib.Path(__file__).resolve().parent.parent / "viva_core"
    offenders = []
    for f in pkg.glob("*.py"):
        for line in f.read_text().splitlines():
            s = line.strip()
            if s.startswith(("import vivarium_workbench", "from vivarium_workbench")):
                offenders.append(f"{f.name}: {s}")
    assert not offenders, "viva_core must not depend back on vivarium_workbench:\n" + "\n".join(offenders)
