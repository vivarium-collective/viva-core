"""The Section registry's own invariants — the surface-agnostic half of the drift
guards. (The surface-specific halves — every ``spa_kind`` honest against the live SPA,
every ``mcp_tool`` honest against the connector — live with those surfaces in the
front-ends that consume this registry.)"""
from __future__ import annotations

from viva_core.study_sections import (
    STUDY_SECTIONS,
    section_labels,
    spa_kinds,
    study_sections,
)

_REQUIRED = {"id", "label", "spa_kind", "mcp_tool"}


def test_every_section_has_the_required_keys():
    for section in STUDY_SECTIONS:
        assert _REQUIRED <= set(section), f"{section.get('id')} missing {_REQUIRED - set(section)}"


def test_ids_and_spa_kinds_are_unique():
    ids = [s["id"] for s in STUDY_SECTIONS]
    kinds = [s["spa_kind"] for s in STUDY_SECTIONS]
    assert len(ids) == len(set(ids)), "duplicate section id"
    assert len(kinds) == len(set(kinds)), "duplicate spa_kind"


def test_study_sections_returns_independent_copies():
    a = study_sections()
    a[0]["label"] = "MUTATED"
    assert study_sections()[0]["label"] != "MUTATED"
    assert STUDY_SECTIONS[0]["label"] != "MUTATED"


def test_spa_kinds_preserves_display_order():
    assert spa_kinds() == [s["spa_kind"] for s in STUDY_SECTIONS]


def test_section_labels_maps_each_kind_to_its_canonical_label():
    labels = section_labels()
    assert labels == {s["spa_kind"]: s["label"] for s in STUDY_SECTIONS}
    # the canonical names win over the SPA's insider ones
    assert labels["visualize"] == "Figures"
    assert labels["audit"] == "Tests"
