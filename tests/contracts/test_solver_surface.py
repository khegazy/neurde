# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What a solver is allowed to carry.

Two invariants the information-architecture plan gates every change on (§5):
session-level escape hatches stay unbuilt (physics scratch uses the gated
``fields.dev`` partition instead), and optionality on `BaseSolver` does not grow.

The plan words the second one as *"no `X | None` on `BaseSolver` that is not a
capability object"*. Taken literally that is not the state of the code -- the
solver carries optional configuration (a surrogate has no physics and no velocity
set) and two optional request slots -- and reaching it would mean sentinels or
empty objects for each, which is a redesign rather than a gate. So this file
enforces the intent instead, as a ratchet: every optional attribute is listed
with what kind of thing it is, a new one fails until it is classified, and the
list can only get shorter. That is weaker than the plan's sentence and is
recorded as such rather than quietly passing.

See ``docs/issues/information_architecture_implementation_plan.md``.
"""

from __future__ import annotations

from neurde.solver.base import BaseSolver

# --------------------------------------------------------------------------- #
# The optional surface, by kind.
#
# CAPABILITY: an optional collaborator -- absent because the run does not use
#   that capability. These are what the plan's sentence permits.
# DERIVED: the product of a derivation that may not have run.
# REQUEST: a live slot meaning "nothing asked for" / "not stopped".
# --------------------------------------------------------------------------- #

CAPABILITY = {
    "lattice",
    "obstacles",
    "physics",
    "refinement",
    "rollout_state",
    "runtime_control",
    "conservation_monitor_config",
}
DERIVED = {
    "scale_report",
    "normalization_report",
}
REQUEST = {
    "control_checkpoint_request",
    "control_stop_reason",
}

CLASSIFIED = CAPABILITY | DERIVED | REQUEST


def _optional_annotations() -> set[str]:
    """Attribute names on `BaseSolver` whose declared type admits None."""
    return {
        name
        for name, annotation in BaseSolver.__annotations__.items()
        if "| None" in str(annotation) or "Optional" in str(annotation)
    }


def test_every_optional_attribute_is_classified() -> None:
    """
    A new `X | None` on a solver has to be named here before it is allowed.

    This is the ratchet. It does not judge whether the optionality is right; it makes
    adding more of it a deliberate act, which is what the plan was after.
    """
    found = _optional_annotations()
    unclassified = sorted(found - CLASSIFIED)
    assert not unclassified, (
        "these optional attributes on `BaseSolver` are not classified in "
        f"{__file__}: {unclassified}. Add each to CAPABILITY / DERIVED "
        "/ REQUEST with the reason it may be absent, or give it a non-optional "
        "type."
    )


def test_the_classification_does_not_name_attributes_that_are_gone() -> None:
    """The list shrinks with the code; a stale entry means the ratchet slipped."""
    found = _optional_annotations()
    stale = sorted(CLASSIFIED - found)
    assert not stale, (
        f"{stale} are classified as optional but `BaseSolver` no longer declares "
        "them so. Remove them from the lists in this file."
    )


def test_no_capability_is_reclassified_as_plain_state() -> None:
    """The three kinds are disjoint, so an attribute has exactly one reason."""
    for a, b in (
        (CAPABILITY, DERIVED),
        (CAPABILITY, REQUEST),
        (DERIVED, REQUEST),
    ):
        assert not (a & b), f"classified twice: {sorted(a & b)}"


def test_solver_has_no_dev_escape_hatch() -> None:
    """
    The rollout session is not a scratch bag.

    Authoring scratch uses ``fields.dev`` on the live carrier (see
    ``docs/kinetic-theory/fields.qmd``); it must never appear on ``BaseSolver``.
    """
    assert not hasattr(BaseSolver, "dev"), (
        "`BaseSolver.dev` exists. Park scratch on the carrier's dev partition "
        "or promote it into variables() / solver state."
    )


def test_fields_dev_is_catalog_excluded_partition() -> None:
    """
    The carrier's dev partition is bounded, not a second untyped session bag.

    Production code must not reference it (``tests/fields/test_fields_policy.py``),
    and it is excluded from the catalog and rollout IO.
    """
    from neurde.fields import Fields
    from neurde.fields.constants import CATALOG_PARTITIONS, FIELD_PARTITIONS

    assert hasattr(Fields, "dev")
    assert "dev" in FIELD_PARTITIONS
    assert "dev" not in CATALOG_PARTITIONS
