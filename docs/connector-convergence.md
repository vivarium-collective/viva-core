# Connector convergence: native experiments and recorded evidence

This slice implements the dependency direction defined by extraction-plan.md and
executor-seam.md. It does not relocate all of the existing live MCP tools.

## Shared record and capability contract

* `recorded_investigation` owns the v1 neutral interchange validator and
  read-only projections over standard workspace study-owned `runs.db` files.
  It uses the workspace layout resolver, explicit archive/import markers,
  original run IDs and manifests. Read-only SQLite connections avoid invoking
  Workbench writers/migrations; no second run database, UI or server dependency.
  Scope: recorded-import SQLite histories only. Existing live Zarr/Parquet
  readers continue to use their existing paths pending extraction.
* `recorded_mcp` owns the optional FastMCP archived-tool definitions. Hosts
  supply a scoped RecordedWorkspace accessor; the visualization host supplies
  its App resource and renderer. Hosted access must be explicitly configured
  by the operator for a public snapshot, never a caller-supplied path.
* `connector_capabilities.capability_report` is a versioned service capability
  report, intentionally distinct from `capabilities.CAPABILITY_TAGS` (per-run
  data tags). The report reflects bound executors and archive markers; a
  compose-api submission route does not imply native runtime support.

The Workbench remains the workspace importer, writer, UI and publisher. Its
recorded read paths use the same reader as hosted viva-mcp. It retains live
domain read adapters until the existing extraction phases move them. Hosted
viva-mcp remains compose-api's connector and uses the existing job APIs and
authentication policy, with no Workbench package dependency.

## Existing executor seam: optional canonical plan extension

```python
from viva_core.executor import set_executor
from viva_core.experiment_execution import ExperimentExecutor, execute_reserved_plan

# A trusted, installed host executor may implement:
# execute_experiment_plan(workspace, planned) -> list[dict]
# native_execution = True  # only if it actually uses a native runtime
```

The host registers an executor; there is no executor/module/path selection from
MCP request data. `execute_reserved_plan` expects a complete fresh canonical
plan from the Discovery Engine's Increment 4 experiment planner. It checks
the canonical spec identities, full reservations, duplicate replicate and
run limits, and exact returned replicate identities. It refuses partial,
reused, archived or incomplete work. The host still owns authorization,
resource policy, model resolution, numerical execution, receipt validation,
storage, failure/retry handling and measurement authority. The extension
does not turn client assertions about budget or scientific validity into
trusted authorization.

Only a live host that explicitly provides this extension (or binds it via the
existing Executor context) registers `execute_experiment_plan`. The existing
LocalExecutor need not implement the extension until its native runner is
installed. The planner module must be available (the tested source branch
includes Increment 4, which is newer than the earlier release); no import of
it occurs unless dispatch is attempted.

## Convergence test

The compiler flagship's `test_mcp_discovery.py` drives the existing two-cycle
scientific policy with fresh compiled native simulations through the optional
local plan tool and the existing hosted compose-api submit/status/fetch tools.
The hosted test uses the real typed HTTP client and a loopback protocol fixture
with an installed native worker. It is not real compose-api worker admission,
cluster execution, production auth or a deployed ChatGPT connector. The
canonical scientific evidence and the source/receipt digests cross the
connector. A shared archive is the regression target for the read surface.

## Next cut

1. Merge/release core first, then update the dependent connector PRs and locks.
2. Move remaining live reader/tool slices through the original E1–E3 migration.
3. Implement the generic native execution provider in the regular local
   executor and in published compose-api environments (one backend semantics,
   no special public batch-execution bypass).
4. Adopt standard run receipts/datasets for live study writes and support
   chunked spatial data per viva-emitters. Drive Discovery Engine's native live
   persistence and gate advancement; a recorded cycle cannot resume.
5. Extend the backend capability inventory with actual environment manifests,
   resource limits and native ABI providers; retain host authorization.
