# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/physics_schemes/acoustic/parameters.py`: the layered medium a case authors
becomes per- layer tensors that move between unit systems like the quantity each one
holds.

A layer always states its sound speed; its density and viscosity are the ambient ones
where unset. The layer values are a density, a velocity and a kinematic viscosity, and the
interfaces a length: a physical case converts each by its own factor.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.physics.acoustic import AcousticMedium
from neurde.physics_schemes.acoustic.parameters import AcousticPhysicsParameters
from pydantic import ValidationError
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.contexts import acoustic_parameters, case_context

CASE = "acoustic/mvp"
"""Authored in lattice units: ambient ν = 1/3000, a 220 x 180 grid."""

AMBIENT_DENSITY = "++case.physics.parameters.reference.density=2.0"
"""So that a layer that leaves its density unset is told apart from one that sets 1."""

TWO_LAYERS = (
    "++case.physics.parameters.medium={axis: 1, interfaces: [90], layers: ["
    "{fluid_sound_speed: 0.5}, "
    "{fluid_sound_speed: 2.0, density: 3.0, kinematic_viscosity: 0.002}]}"
)


LAYER = {"fluid_sound_speed": 1.0}


def parameters(*overrides: str) -> AcousticPhysicsParameters:
    return acoustic_parameters(case_context(compose_case(CASE, overrides)))


def test_a_case_without_a_medium_is_uniform() -> None:
    p = parameters()

    assert p.medium_axis is None
    for name in (
        "layer_density",
        "layer_fluid_sound_speed",
        "layer_kinematic_viscosity",
        "interfaces",
    ):
        assert getattr(p, name) is None, name


def test_a_layer_takes_the_ambient_density_and_viscosity_where_it_states_none() -> None:
    p = parameters(AMBIENT_DENSITY, TWO_LAYERS)

    assert p.medium_axis == 1
    torch.testing.assert_close(p.layer_density, torch.tensor([2.0, 3.0]).double())
    torch.testing.assert_close(
        p.layer_fluid_sound_speed, torch.tensor([0.5, 2.0]).double()
    )
    assert p.kinematic_viscosity is not None
    torch.testing.assert_close(
        p.layer_kinematic_viscosity,
        torch.stack([p.kinematic_viscosity, torch.tensor(0.002).double()]),
    )
    torch.testing.assert_close(p.interfaces, torch.tensor([90.0]).double())


def test_each_layer_value_converts_by_the_quantity_it_holds() -> None:
    context = case_context(
        compose_case(CASE, (*UNIT_VARIANTS["SI_scaled"], AMBIENT_DENSITY, TWO_LAYERS))
    )
    table = context.units
    authored = acoustic_parameters(context)
    lattice = authored.converted(table)

    for name, quantity in (
        ("layer_density", "density"),
        ("layer_fluid_sound_speed", "velocity"),
        ("layer_kinematic_viscosity", "kinematic_viscosity"),
        ("interfaces", "interface_position"),
    ):
        entry = table.get(quantity)
        assert entry is not None
        factor = entry.factor
        assert factor != 1.0, f"{name}: a factor of 1 would prove nothing"
        torch.testing.assert_close(
            getattr(lattice, name), getattr(authored, name) / factor, rtol=1e-14, atol=0
        )
        assert getattr(lattice.case, name) is getattr(authored, name)
    assert lattice.medium_axis == authored.medium_axis


def test_a_medium_is_part_of_the_run_identity() -> None:
    uniform = case_context(compose_case(CASE)).identity
    layered = case_context(compose_case(CASE, (TWO_LAYERS,))).identity

    assert uniform is not None
    assert layered is not None
    assert uniform.key != layered.key


@pytest.mark.parametrize(
    ("block", "message"),
    [
        pytest.param(
            {"axis": 1, "layers": [LAYER, LAYER], "interfaces": []},
            "2 layers need 1 interface between them, got 0",
            id="too-few-interfaces",
        ),
        pytest.param(
            {"axis": 1, "layers": [LAYER], "interfaces": [5.0]},
            "1 layer needs 0 interfaces between them, got 1",
            id="too-many-interfaces",
        ),
        pytest.param(
            {"axis": 1, "layers": [LAYER] * 3, "interfaces": [9.0, 9.0]},
            "must increase",
            id="interfaces-not-increasing",
        ),
        pytest.param(
            {"axis": 1, "layers": [{"fluid_sound_speed": 0.0}]},
            "greater than 0",
            id="non-positive-sound-speed",
        ),
        pytest.param(
            {"axis": -1, "layers": [LAYER]}, "greater than or equal to 0", id="axis"
        ),
        pytest.param({"axis": 1, "layers": []}, "at least 1", id="no-layers"),
        pytest.param(
            {"axis": 1, "layers": [{**LAYER, "viscosity": 1.0}]},
            "Extra inputs",
            id="unknown-layer-key",
        ),
        pytest.param(
            {"axis": 1, "layers": [{"density": 2.0}]},
            "fluid_sound_speed",
            id="layer-without-a-sound-speed",
        ),
    ],
)
def test_a_medium_that_does_not_describe_layers_is_refused(
    block: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        AcousticMedium.model_validate(block)


def test_the_layering_axis_must_be_an_axis_of_the_run() -> None:
    overrides = TWO_LAYERS.replace("axis: 1", "axis: 2")

    with pytest.raises(ValueError, match="not an axis of a 2-D run"):
        parameters(overrides)
