# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/physics_schemes/base/physics_parameters.py`: the parameters move to lattice units
by `converted`, come back as their `case`, and answer to a name.

Converted parameters keep the record that they came from. The way back is that record,
so it is exact in every unit system and every precision.
"""

from __future__ import annotations

from dataclasses import fields

import pytest
import torch
from neurde.physics_schemes.base.physics_parameters import BasePhysicsParameters
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.contexts import case_context

CASES = [
    "testing/minimal",
    "testing/minimal_compressible",
    "testing/minimal_mhd",
    "testing/minimal_swe",
    "sod/subsonic",
]

DERIVED = {
    "testing/minimal": (),
    "testing/minimal_weakly": ("fluid_sound_speed", "velocity_init"),
    "testing/minimal_mhd": ("fluid_sound_speed", "velocity_init"),
    "testing/minimal_swe": ("celerity", "velocity_init"),
    "testing/minimal_compressible": ("Cv", "Cp"),
}

REFERENCE_FIELDS = {
    "testing/minimal": ("density", "fluid_sound_speed"),
    "testing/minimal_weakly": ("density",),
    "testing/minimal_mhd": ("density",),
    "testing/minimal_swe": ("height",),
    "testing/minimal_compressible": ("density", "temperature"),
}


def leaves(parameters: BasePhysicsParameters) -> dict[str, torch.Tensor]:
    """Every tensor the parameters answer to by name: fields, derived and reference."""
    referenced = tuple(
        f.name for f in fields(parameters.reference) if f.name != "source"
    )
    named = {
        name: parameters.by_name(name)
        for name in (*parameters.own_names(), *referenced)
    }
    return {
        name: value for name, value in named.items() if isinstance(value, torch.Tensor)
    }


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize(
    ("variant", "converts"),
    [
        pytest.param("SI_scaled", True, id="physical-units"),
        pytest.param("lattice", False, id="lattice-units"),
    ],
)
def test_the_case_of_converted_parameters_is_the_record_they_came_from(
    case: str, variant: str, converts: bool
) -> None:
    """A physical case has something to convert; a lattice one converts nothing."""
    context = case_context(compose_case(case, UNIT_VARIANTS[variant]))
    authored = context.physics_parameters
    lattice = authored.converted(context.units)
    assert lattice.is_converted and not authored.is_converted
    assert lattice.case is authored and authored.case is authored
    in_lattice, stated = leaves(lattice), leaves(authored)
    moved = [
        name
        for name, value in stated.items()
        if not torch.equal(in_lattice[name], value)
    ]
    assert bool(moved) is converts


@pytest.mark.parametrize("case", sorted(DERIVED))
def test_named_lookup_reaches_fields_properties_and_reference(case: str) -> None:
    """
    `by_name` answers for everything a case may name.

    A `convection_velocity:` selector, a learned equilibrium's input channels and a
    runtime-control target all name a parameter as a string, so the lookup has to reach
    derived quantities and the reference subsection, not only the fields.
    """
    parameters = case_context(
        compose_case(case, UNIT_VARIANTS["lattice"])
    ).physics_parameters

    assert "reference" not in parameters.own_names()
    for name in (*DERIVED[case], *REFERENCE_FIELDS[case]):
        assert parameters.by_name(name) is not None, f"{case}: {name} looked up as None"
    assert parameters.by_name("not_a_parameter") is None


def test_a_numeric_lookup_refuses_a_name_that_holds_a_string() -> None:
    parameters = case_context(
        compose_case("testing/minimal_compressible")
    ).physics_parameters

    assert isinstance(parameters.tensor_by_name("specific_heat_ratio"), torch.Tensor)
    assert parameters.tensor_by_name("no_such_parameter") is None
    with pytest.raises(TypeError, match="not a number"):
        parameters.tensor_by_name("freestream_hold")
