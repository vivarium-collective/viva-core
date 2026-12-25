# viva-core

The lean, reusable **Vivarium domain + MCP connector core** — shared by
[`vivarium-workbench`](https://github.com/vivarium-collective/vivarium-workbench),
the hosted `viva-mcp` connector, and other front-ends (notebooks, CLIs, custom UIs).

```
  viva-core  (domain lib + MCP connector — lean, no FastAPI / Chromium)
     ▲                     ▲                        ▲
  vivarium-workbench   viva-mcp (hosted)      other front-ends
  (FastAPI+SPA+export)  — reuses viva-core      (notebook, CLI, …)
```

## Why

The MCP connector machinery and the domain logic it projects used to live *inside*
`vivarium-workbench`, whose dependencies are heavy (FastAPI/uvicorn for serving,
playwright+Chromium + pypdf for PDF/PNG export). So any front-end — Claude Science
included — had to install the whole dashboard, Chromium and all, just to use the
connector. `viva-core` is the extracted lean core: the domain logic + the MCP
connector, with none of the serving or browser weight. `vivarium-workbench` becomes
a FastAPI/SPA/export front-end *over* `viva-core`.

## Status

**Extraction in progress** (phases E1→E3). See
[`docs/extraction-plan.md`](docs/extraction-plan.md) for the dependency cut-line,
what moves vs stays, the migration mechanics, and the phasing. Modules migrate in
one slice at a time; dependencies are added per migrated module so the package stays
installable at every step.

**The executor seam** (`viva_core.executor`) — the one place viva-core reaches the host's run-execution layer (an `Executor` protocol the host binds once; LocalExecutor in the workbench, ComposeExecutor in viva-mcp). See `docs/executor-seam.md`.

**Migrated so far** (E1a — leaf modules, zero internal lib deps):
- `viva_core.study_sections` — the Study-view Section registry (one source of truth
  for the sections a study is shown in, across the SPA, published bundles, the
  Claude-artifact browsers, and the connector tools).
- `viva_core.atomic_io` — all-or-nothing file writes.
- `viva_core.yaml_io` — YAML load/round-trip with a parse-scope context.
- `viva_core.env_fingerprint` — the simulator-environment fingerprint (`compute_env` /
  `env_id`) that stamps and compares saved runs for reproducibility.
- `viva_core.curated_modules` — the curated-module registry and its pinned, PyPI-only installer.
- `viva_core.errors` — the `APIError` family.
- `viva_core.agents0` — composite store-nesting helper.
- `viva_core.refusal` — the refusal/decline record.
- `viva_core.path_safety` — the workspace-containment guard (`plain_name`,
  `resolve_inside`) that keeps request-derived names + file refs inside the workspace.
- `viva_core.result_fingerprint`, `agents0`-backed run-result identity.
- `viva_core.study_derivations` — study-derived fields (needs `viva-workspace`).
- `viva_core.investigation_members`, `run_log`, `environments`, `scaffold_yaml` —
  investigation membership, run logging, environment records, scaffold YAML shapes.
- `viva_core.workspace_paths` (viva-workspace-backed layout resolver), `_root` (workspace-root
  accessor), `run_store` (run-store path/kind), `study_ontology` (status×verdict derivation).
- `viva_core.json_serialize`, `spec_migration`, `spec_norm`, `field_migrate`, `study_migrate`,
  `run_commands`, `param_enforcement`, `capabilities`, `runs_index`, `study_kind` — domain
  serialization, schema migration/normalization, run-command + capability + run-index helpers.

## Develop

```bash
pip install -e '.[dev]'
pytest
```

## Connector convergence: recorded investigations and native plan execution

See [docs/connector-convergence.md](docs/connector-convergence.md) for the shared recorded-evidence contract, capability report, and optional canonical experiment-plan extension of the executor seam. The remaining live connector migration still follows E1–E3; this slice does not replace compose-api or the Discovery Engine's scientific operations.
