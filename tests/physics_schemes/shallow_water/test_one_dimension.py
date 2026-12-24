# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/physics_schemes/shallow_water`: a channel (D1Q3) and the axes a depth-averaged
physics has.

Shallow water has one or two horizontal axes. A flow that does not vary along ``y`` is
the same channel in two dimensions and in one, so a gravity wave must decay alike in both
once the bulk viscosity says the same longitudinal viscosity. With ``sigma = 2 nu (S -
tr(S) / D) + eta tr(S)`` the longitudinal one is ``2 nu (1 - 1 / D) + eta``: ``nu + eta``
in two dimensions, ``eta`` in one. The reference ratio ``eta_0 / nu = (D + 2) / D - d ln
P0 / d ln h`` [@Hosseini2025, Eq. 36] is 1 and 0 in two dimensions and 2 and 1 in one, which
is that same longitudinal viscosity (2 nu and nu) for the two splits.
"""

from __future__ import annotations

import math
from typing import Literal

import pytest
import torch
from neurde.config.physics.shallow_water import ShallowWaterParameters
from neurde.physics_schemes.shallow_water.physics import ShallowWater
from neurde.physics_schemes.shallow_water.shifted import reference_bulk_viscosity_ratio
from tests.support.cases import apply_periodic_box, compose_case
from tests.support.physics import lattice, physics_for
from tests.support.solvers import build_solver, rollout_from_observables

CELLS = 64
GRAVITY = 0.02
STEPS = 400
FROM_STEP = 100


def gravity_wave_decay_rate(
    dim: int,
    split: Literal["lattice", "hydrostatic"],
    bulk_viscosity_ratio: float | None = None,
) -> float:
    """The envelope of a standing gravity wave of ``k = 2 pi / CELLS`` along ``x``
    (``h`` and ``h0 u / c`` in quadrature) decays at ``exp(-rate t)``; in two dimensions
    the grid is 4 cells wide along ``y`` and the wave does not vary along it."""
    run_cfg = compose_case(
        "testing/minimal_swe", [f"lattice={ {1: 'd1q3', 2: 'd2q9'}[dim] }"]
    )
    grid = [CELLS] if dim == 1 else [CELLS, 4]
    apply_periodic_box(run_cfg, grid, steps=STEPS)
    parameters = run_cfg.simulation.physics.parameters
    assert isinstance(parameters, ShallowWaterParameters)
    parameters.kinematic_viscosity, parameters.reynolds = 0.02, None
    parameters.pressure_split, parameters.gravity = split, GRAVITY
    parameters.bulk_viscosity_ratio = bulk_viscosity_ratio
    solver, _ = build_solver(run_cfg)

    x = torch.arange(CELLS, dtype=torch.float64)
    k = 2.0 * math.pi / CELLS
    shape = (1, 1, *grid)
    height = (1.0 + 0.001 * torch.cos(k * x)).view(CELLS, *([1] * (dim - 1)))
    observables = {
        "height": height.expand(*grid).clone().view(shape),
        "velocity": torch.zeros(1, dim, *grid, dtype=torch.float64),
        "temperature": torch.ones(shape, dtype=torch.float64),
    }
    recorded = rollout_from_observables(solver, observables, steps=STEPS)

    def amplitude(field: torch.Tensor) -> torch.Tensor:
        along_x = field.mean(-1) if dim == 2 else field
        return torch.hypot(
            2.0 / CELLS * (along_x * torch.cos(k * x)).sum(-1),
            2.0 / CELLS * (along_x * torch.sin(k * x)).sum(-1),
        )

    envelope = torch.hypot(
        amplitude(recorded["height"][0, 0]),
        amplitude(recorded["velocity"][0, 0]) / math.sqrt(GRAVITY),
    )
    return -math.log(float(envelope[STEPS - 1] / envelope[FROM_STEP - 1])) / (
        STEPS - FROM_STEP
    )


@pytest.mark.parametrize(
    ("split", "dim", "expected"),
    [
        ("lattice", 2, 1.0),
        ("hydrostatic", 2, 0.0),
        ("lattice", 1, 2.0),
        ("hydrostatic", 1, 1.0),
    ],
)
def test_the_reference_bulk_viscosity_is_the_one_of_the_dimension(
    split: str, dim: int, expected: float
) -> None:
    assert reference_bulk_viscosity_ratio(split, dim) == pytest.approx(expected)


@pytest.mark.parametrize("split", ["lattice", "hydrostatic"])
def test_a_channel_decays_a_gravity_wave_as_the_flow_that_does_not_vary_along_y(
    split: Literal["lattice", "hydrostatic"],
) -> None:
    one = gravity_wave_decay_rate(1, split)
    two = gravity_wave_decay_rate(2, split)

    assert one > 0.0
    assert one == pytest.approx(two, rel=1e-9)


@pytest.mark.parametrize("two_dimensional_ratio", [0.0, 3.0])
def test_a_bulk_viscosity_is_the_longitudinal_viscosity_of_its_dimension(
    two_dimensional_ratio: float,
) -> None:
    """``eta / nu = r`` in two dimensions has the longitudinal viscosity of ``r + 1`` in
    one; the two-dimensional constant read as the one-dimensional one is another
    flow."""
    two = gravity_wave_decay_rate(2, "lattice", two_dimensional_ratio)
    one = gravity_wave_decay_rate(1, "lattice", two_dimensional_ratio + 1.0)
    misread = gravity_wave_decay_rate(1, "lattice", two_dimensional_ratio)

    assert one == pytest.approx(two, rel=1e-9)
    assert misread != pytest.approx(two, rel=0.1)


def test_a_depth_averaged_physics_has_no_third_axis() -> None:
    with pytest.raises(ValueError, match="one or two horizontal axes"):
        physics_for(
            ShallowWater,
            {
                "gravity": 0.04,
                "reynolds": 100.0,
                "Fr": 0.3,
                "reference": {"height": 1.0},
            },
            velocity_set=lattice("D3Q27"),
            dimension=3,
            grid=(4, 4, 4),
        )
