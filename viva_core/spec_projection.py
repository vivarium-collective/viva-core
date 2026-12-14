"""Pure study-spec shape/projection helpers.

baseline_head picks the headline baseline model from the dict-or-list `conditions.baseline`;
_project_v4_redesign_to_legacy_view synthesises the legacy v3 field names (baseline, variants,
key_assumptions, behavior_tests, purpose.question, ...) in-memory from a redesigned v4 study spec,
so renderers built against v3 keep working. Both are pure dict/list transforms (no I/O, no env
worker, no rendering), shared by observables_views, readouts_views, study_runs and investigations.
Extracted from the workbench's study_spec.py / investigations.py.
"""
from __future__ import annotations

def baseline_head(baseline) -> dict:
    """The representative (headline) baseline model dict.

    ``conditions.baseline`` is normally a single mapping, but a **multi-arm
    study** (several baseline arms, each a distinct composite) declares it as a
    *list* of arm mappings. Callers that want the primary baseline model — for
    the study shell's headline composite/config — use this to treat both shapes
    uniformly: it returns the mapping as-is, the first arm mapping of a list, or
    ``{}`` for anything else. Call sites that must cover *every* arm (composite
    collection, catalog impact) iterate the list directly instead.
    """
    if isinstance(baseline, dict):
        return baseline
    if isinstance(baseline, list):
        for arm in baseline:
            if isinstance(arm, dict):
                return arm
    return {}


def _project_v4_redesign_to_legacy_view(spec: dict) -> dict:
    """Project a redesigned v4 study spec onto legacy-shaped synonyms.

    The dashboard's study-detail page + report renderer were built against
    the v3 field names (``baseline``, ``variants``, ``key_assumptions``,
    ``behavior_tests``, ``purpose.question``, etc.). To avoid rewriting the
    whole renderer, we synthesise those legacy fields IN-MEMORY from the
    new structured shape. The originals stay in place so v4-aware code
    (e.g. ``render_v4_test_charts``) can still read them.

    Adds:
      - ``purpose.question`` ← top-level ``question``
      - ``key_assumptions`` ← ``[a.text for a in assumptions]``
      - ``baseline`` ← single-entry list synthesised from ``conditions.baseline``
      - ``variants`` ← ``conditions.variants`` projected onto legacy variant shape
      - ``behavior_tests`` ← legacy projection of ``tests[]``
      - ``status`` ← unchanged

    The v3 baseline ``name`` is filled with the study slug since v4
    collapses to a single baseline per study.
    """
    out = dict(spec)
    cond = out.get("conditions") or {}

    # purpose.question — fed by ``question`` paragraph
    if out.get("question"):
        purpose = dict(out.get("purpose") or {})
        purpose.setdefault("question", out["question"])
        out["purpose"] = purpose

    # key_assumptions — flatten assumptions[].text
    if out.get("assumptions") and not out.get("key_assumptions"):
        out["key_assumptions"] = [
            a.get("text", "") for a in out["assumptions"] if isinstance(a, dict)
        ]

    # expert_decisions_needed — canonical authored field is ``design_pivot_required``
    # (a list of decision/pivot dicts). The study-detail "Pre-run expert review"
    # panel + the report (walkthrough.js) read ``expert_decisions_needed``, so
    # mirror the canonical field onto that legacy name when it isn't already set.
    # ``design_pivot_required`` is also validly authored as a bare boolean flag
    # (``true`` = "a reviewer choice is required" without enumerated questions);
    # only mirror the list form, else the consumers — which iterate the value —
    # receive a bool and the template render dies ("'bool' object is not iterable").
    if isinstance(out.get("design_pivot_required"), list) and not out.get(
        "expert_decisions_needed"
    ):
        out["expert_decisions_needed"] = out["design_pivot_required"]

    # baseline — synthesise the v3 single-baseline list shape (headline arm
    # for a multi-arm study)
    bl = baseline_head(cond.get("baseline"))
    if bl.get("composite") and not out.get("baseline"):
        out["baseline"] = [{
            "name": out.get("name") or "baseline",
            "composite": bl["composite"],
            "params": dict(bl.get("params") or {}),
        }]

    # variants — re-shape new variants list onto the legacy projection.
    # v4 variants may declare their own ``composite`` (a different
    # generator than the baseline); we pass that through so the variant
    # runner can pick it up without first looking up a baseline entry.
    new_variants = cond.get("variants") or []
    baseline_name = out.get("name") or "baseline"
    baseline_composite = bl.get("composite")
    if new_variants and not out.get("variants"):
        out["variants"] = [{
            "name": v.get("name"),
            "composite": v.get("composite"),  # may be None — falls back to base_composite lookup
            "base_composite": v.get("base_composite", baseline_name),
            "parameter_overrides": dict(v.get("parameter_overrides") or v.get("params") or {}),
            "description": v.get("description", ""),
        } for v in new_variants if isinstance(v, dict)]

    # simulation_set — the single CANONICAL run set. We normalise every
    # documented alias into it so the study-detail Simulations tab + the
    # report's "What we ran" section read from one source:
    #   - ``conditions.baseline`` / ``conditions.variants`` (v4 structured)
    #   - top-level ``baseline`` / ``variants`` (v3 legacy lists)
    #   - ``conditions.model_settings`` (shared model knobs, merged into params)
    #   - parameter-override ``interventions`` (folded into variants; text-only
    #     interventions — no parameter_overrides/params — stay as interventions).
    # All aliases remain readable in place; we only ADD the canonical set.
    # The baseline appears as a leading "baseline" entry so the tab isn't
    # empty when there are no variants.
    if "simulation_set" not in out:
        ms = cond.get("model_settings")
        model_settings = dict(ms) if isinstance(ms, dict) else {}

        # Effective baseline — prefer the v4 conditions.baseline dict, else the
        # first entry of a top-level v3 baseline list.
        eff_bl_composite = baseline_composite
        eff_bl_params = dict(bl.get("params") or {})
        eff_bl_name = baseline_name
        if not eff_bl_composite:
            top_bl = out.get("baseline")
            if isinstance(top_bl, list) and top_bl and isinstance(top_bl[0], dict):
                eff_bl_composite = top_bl[0].get("composite")
                eff_bl_params = dict(top_bl[0].get("params") or {})
                eff_bl_name = top_bl[0].get("name") or baseline_name

        # A bare Step/Process baseline has no ``composite``; fall back to its
        # dotted address (conditions.baseline.step/process, else the top-level
        # v3 baseline list) so the canonical run set — and every surface derived
        # from it (report "What we ran", Build/Conditions tab) — still renders a
        # baseline entry instead of showing blank.
        eff_bl_model = eff_bl_composite
        if not eff_bl_model:
            top_bl0 = out.get("baseline")
            top_bl0 = top_bl0[0] if (isinstance(top_bl0, list) and top_bl0
                                     and isinstance(top_bl0[0], dict)) else {}
            eff_bl_model = (bl.get("step") or bl.get("process")
                            or top_bl0.get("step") or top_bl0.get("process"))

        # Effective variants — union of conditions.variants and any top-level
        # variants list (de-duplicated by name; conditions wins).
        eff_variants = [v for v in new_variants if isinstance(v, dict)]
        seen_names = {v.get("name") for v in eff_variants}
        top_variants = out.get("variants")
        if isinstance(top_variants, list):
            for v in top_variants:
                if isinstance(v, dict) and v.get("name") not in seen_names:
                    eff_variants.append(v)
                    seen_names.add(v.get("name"))

        # Fold parameter-override interventions into variants; keep text-only
        # interventions (no parameter_overrides/params) under ``interventions``.
        for iv in (out.get("interventions") or []):
            if not isinstance(iv, dict):
                continue
            overrides = iv.get("parameter_overrides") or iv.get("params")
            if overrides and iv.get("name") not in seen_names:
                eff_variants.append({
                    "name":                iv.get("name"),
                    "composite":           iv.get("composite"),
                    "parameter_overrides": dict(overrides),
                    "description":         iv.get("description", ""),
                })
                seen_names.add(iv.get("name"))

        sim_set = []
        if eff_bl_model:
            sim_set.append({
                "name":        eff_bl_name + "-baseline",
                "kind":        "single",
                "base_model":  eff_bl_model,
                "is_baseline": True,
                "description": "Reference run for the study — variants below perturb this.",
                "params":      {**model_settings, **eff_bl_params},
            })
        for v in eff_variants:
            sim_set.append({
                "name":        v.get("name"),
                "kind":        v.get("kind", "single"),
                "base_model":  v.get("composite") or v.get("base_composite") or eff_bl_model,
                "description": v.get("description", ""),
                "params":      {**model_settings, **dict(v.get("parameter_overrides") or v.get("params") or {})},
                "status":      v.get("status", "ready"),
            })
        if sim_set:
            out["simulation_set"] = sim_set

    # behavior_tests — keep ``tests`` as-is for v4-aware code; expose a
    # legacy projection so the v3 detail page has something to enumerate.
    new_tests = out.get("tests")
    if isinstance(new_tests, list) and "behavior_tests" not in out:
        out["behavior_tests"] = [{
            "name": t.get("name"),
            "en": t.get("question") or t.get("name"),
            "measure": t.get("measure"),
            "expect": t.get("pass_if"),
            "status": t.get("status"),
            # Carry the authored classification through the legacy projection so
            # the report (walkthrough.js test-card chip) shows primary/supporting/
            # etc. instead of defaulting every v4 test to "unclassified".
            "classification": t.get("classification"),
        } for t in new_tests if isinstance(t, dict)]

    # interventions placeholder — the legacy validator + renderer expect
    # a list; v4 doesn't carry interventions yet.
    out.setdefault("interventions", [])
    # runs default — populated by _study_detail_spec from runs.db
    out.setdefault("runs", [])
    return out
