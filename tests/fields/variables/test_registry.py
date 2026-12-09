# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/fields/variables/registry.py`: the variables of a run.

`Variables` is created holding only the core variables and grows as models declare into
it; sealing checks every variable that is converted or recorded against the units.
"""

from __future__ import annotations

import pytest
from neurde.fields.variables.registry import Variables
from neurde.fields.variables.spec import VariableSpec, mesoscopic
from neurde.units.table import MissingUnitDeclarationError
from tests.support.units import units_table

CORE_CLOCK = {"time", "dt", "time_index", "time_convection"}


def test_new_variables_hold_only_the_core() -> None:
    variables = Variables()
    assert not variables.sealed
    variables.seal(units_table())
    assert set(variables.catalog.names()) == CORE_CLOCK


def test_the_catalog_is_refused_until_the_variables_are_sealed() -> None:
    """A copy taken while models are still declaring would miss what comes after."""
    variables = Variables()
    with pytest.raises(RuntimeError, match="not sealed"):
        variables.catalog
    variables.seal(units_table())
    assert variables.catalog is variables.catalog


def test_declare_adds_a_models_variables() -> None:
    variables = Variables()
    variables.declare((mesoscopic("stability_scale", owner="stability"),))
    variables.seal(units_table())
    assert "stability_scale" in variables.catalog.names()


def test_seal_requires_a_factor_for_every_convertible_variable() -> None:
    units = units_table()
    variables = Variables()
    variables.declare((VariableSpec("phi", "mesoscopic", "convert", owner="x"),))
    units.declare({"phi": None})
    with pytest.raises(MissingUnitDeclarationError, match="phi"):
        variables.seal(units)


def test_seal_requires_an_entry_for_every_recorded_variable() -> None:
    """
    A recorded field says what it is measured in, a pure number included (`-`).

    The writer puts a unit attribute on every recorded dataset, so a variable written to
    disk with no entry fails at the first write; the seal catches it when the model
    binds instead.
    """
    variables = Variables()
    variables.declare((VariableSpec("wall_mask", "obstacles", record=True, owner="x"),))
    with pytest.raises(MissingUnitDeclarationError, match="wall_mask"):
        variables.seal(units_table())
    unrecorded = Variables()
    unrecorded.declare((VariableSpec("scratch", "obstacles", record=False),))
    unrecorded.seal(units_table())


def test_declare_after_seal_is_refused_naming_the_variable() -> None:
    variables = Variables()
    variables.seal(units_table())
    with pytest.raises(RuntimeError, match="late"):
        variables.declare((mesoscopic("late", owner="x"),))


def test_a_repeat_after_seal_is_accepted() -> None:
    """A model declaring into sealed variables what they already hold is a no-op."""
    variables = Variables()
    late = (mesoscopic("late", owner="x"),)
    variables.declare(late)
    variables.seal(units_table())
    variables.declare(late)
    assert "late" in variables.catalog.names()
