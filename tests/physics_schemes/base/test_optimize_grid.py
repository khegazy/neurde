# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/physics_schemes/base/optimize_grid.py`: each grid optimizer names every input it
needs before it derives anything.

`missing_inputs` is what lets the `optimize_grid` app report all of a case's gaps in one
error instead of one per run. These tests pin, per physics, that an empty case lists
every required key and that a complete case lists none.
"""

from __future__ import annotations

from typing import Any

import pytest
from neurde.config.common.discretization import OptimalDerivationConfig
from neurde.physics_schemes.base.optimize_grid import REYNOLDS_INPUTS
from neurde.physics_schemes.registry import get_grid_optimizer
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.optimize_grid import (
    DIFFUSIVE_INPUTS,
)
from neurde.units.flow_reference import FlowReference

REQUIRED_WHEN_EMPTY = {
    "acoustic": [
        "kinematic_viscosity",
        "discretization.optimal.feature_length (the wavelength)",
        "discretization.optimal.sound_speed",
        "discretization.spatial.length (the domain)",
    ],
    "compressible_fluids": [
        "specific_heat_ratio",
        "mach (or reference.velocity)",
        REYNOLDS_INPUTS,
    ],
    "mhd": ["mach", "prandtl_m", REYNOLDS_INPUTS],
    "shallow_water": [
        "gravity",
        "Fr",
        "reference.height",
        "discretization.optimal.u_lattice (the target lattice celerity)",
        REYNOLDS_INPUTS,
    ],
    "weakly_compressible_isothermal_fluids": [REYNOLDS_INPUTS],
}

COMPLETE: dict[str, tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]] = {
    "acoustic": (
        {"kinematic_viscosity": 0.1 / 3.0},
        None,
        {"feature_length": 0.1, "sound_speed": 340.0, "domain_length": (1.0, 1.0)},
    ),
    "compressible_fluids": (
        {"specific_heat_ratio": 1.4, "mach": 0.1, "reynolds": 100.0},
        None,
        {},
    ),
    "mhd": ({"mach": 0.1, "prandtl_m": 1.0, "reynolds": 100.0}, None, {}),
    "shallow_water": (
        {"gravity": 9.81, "Fr": 0.5, "reynolds": 100.0},
        {"height": 1.0},
        {"u_lattice": 0.2},
    ),
    "weakly_compressible_isothermal_fluids": ({"reynolds": 100.0}, None, {}),
}


@pytest.mark.parametrize("physics_type", sorted(REQUIRED_WHEN_EMPTY))
def test_empty_case_lists_every_required_input(physics_type: str) -> None:
    missing = get_grid_optimizer(physics_type).missing_inputs(
        parameters={},
        reference=FlowReference(),
        optimal_cfg=OptimalDerivationConfig(),
        domain_length=None,
    )
    assert missing == REQUIRED_WHEN_EMPTY[physics_type]


@pytest.mark.parametrize("physics_type", sorted(COMPLETE))
def test_complete_case_lists_nothing(physics_type: str) -> None:
    system_parameters, reference, knobs = COMPLETE[physics_type]
    knobs = dict(knobs)
    domain_length = knobs.pop("domain_length", None)
    missing = get_grid_optimizer(physics_type).missing_inputs(
        parameters=system_parameters,
        reference=FlowReference.from_mapping(reference),
        optimal_cfg=OptimalDerivationConfig(**knobs),
        domain_length=domain_length,
    )
    assert missing == []


def test_reynolds_closes_from_reference_velocity_length_and_viscosity() -> None:
    missing = get_grid_optimizer(
        "weakly_compressible_isothermal_fluids"
    ).missing_inputs(
        parameters={"kinematic_viscosity": 1e-4},
        reference=FlowReference(velocity=0.2, length=0.1),
        optimal_cfg=OptimalDerivationConfig(),
        domain_length=None,
    )
    assert missing == []


def test_diffusive_scaling_without_a_viscosity_is_reported() -> None:
    missing = get_grid_optimizer(
        "weakly_compressible_isothermal_fluids"
    ).missing_inputs(
        parameters={"reynolds": 100.0},
        reference=FlowReference(),
        optimal_cfg=OptimalDerivationConfig(scaling="diffusive"),
        domain_length=None,
    )
    assert missing == [DIFFUSIVE_INPUTS]
