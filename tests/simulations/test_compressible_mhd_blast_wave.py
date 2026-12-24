# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`simulations/compressible_mhd/initialize.py`: the MHD blast wave.

The state is a smooth disc of high pressure in a gas at rest, in a uniform field. Each
number the case authors is checked on the state it makes: the scaling of the fastest wave
to the lattice, the pressure of the disc against the pressure outside it, the direction
and the strength of the field, and the plasma beta, which the scaling does not change.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.context.numeric import Numeric
from simulations.compressible_mhd.initialize import (
    BlastWaveIC,
    blast_wave_primitives,
    fastest_wave,
)
from tests.support.assertions import extra, present
from tests.support.cases import compose_case

GAMMA = 5.0 / 3.0
GRID = (64, 64)
CFL = 0.1
NUMERIC = Numeric(dtype=torch.float64, device=torch.device("cpu"))


def blast(**changes: float) -> BlastWaveIC:
    """The authored state, with a sharp edge, so that the disc has one pressure."""
    return BlastWaveIC(cfl=CFL, **{"edge_cells": 0.2, **changes})


def test_the_fastest_wave_of_the_state_is_the_cfl() -> None:
    density, pressure, velocity, field = blast_wave_primitives(
        GRID, GAMMA, blast(), NUMERIC
    )

    fastest = fastest_wave(density, velocity, field, pressure, GAMMA)

    assert float(fastest) == pytest.approx(CFL, rel=1e-12)


def test_the_disc_has_the_authored_pressure_ratio_and_the_gas_is_at_rest() -> None:
    """
    The center of the box is inside the disc and the corner is outside it.

    The scale takes the square of the same factor from both.
    """
    density, pressure, velocity, _ = blast_wave_primitives(
        GRID, GAMMA, blast(pressure_inside=10.0, pressure_outside=0.1), NUMERIC
    )

    assert float(pressure[32, 32] / pressure[0, 0]) == pytest.approx(100.0, rel=1e-9)
    assert float(velocity.abs().max()) == 0.0
    assert float(density.min()) == float(density.max()) == 1.0


def test_the_pressure_outside_the_disc_is_uniform() -> None:
    _, pressure, _, _ = blast_wave_primitives(GRID, GAMMA, blast(radius=0.1), NUMERIC)
    x = (torch.arange(GRID[0], dtype=torch.float64) + 0.5) / GRID[0]
    radial = torch.sqrt((x[:, None] - 0.5) ** 2 + (x[None, :] - 0.5) ** 2)

    outside = pressure[radial > 0.2]

    assert float(outside.max() - outside.min()) < 1e-9 * float(outside.max())


@pytest.mark.parametrize("angle", [0.0, 30.0, 45.0, 90.0])
def test_the_field_is_uniform_and_at_the_authored_angle(angle: float) -> None:
    _, _, _, field = blast_wave_primitives(
        GRID, GAMMA, blast(field_angle_deg=angle), NUMERIC
    )

    assert float(field.amax(dim=(1, 2)).sub(field.amin(dim=(1, 2))).abs().max()) == 0.0
    assert math.degrees(math.atan2(float(field[1, 0, 0]), float(field[0, 0, 0]))) == (
        pytest.approx(angle, abs=1e-9)
    )


def test_the_scaling_does_not_change_the_plasma_beta() -> None:
    """The field takes the factor and the pressure takes its square, so ``2 p / |B|^2``
    outside the disc is the authored ``2 * 0.1 / 1.0**2`` at any ``cfl``."""
    betas = []
    for cfl in (0.05, 0.1):
        _, pressure, _, field = blast_wave_primitives(
            GRID, GAMMA, BlastWaveIC(cfl=cfl, edge_cells=0.2), NUMERIC
        )
        betas.append(float(2.0 * pressure[0, 0] / (field[:, 0, 0] ** 2).sum()))

    assert betas == pytest.approx([0.2, 0.2], rel=1e-12)


def test_the_horizon_of_the_case_is_the_time_the_comments_state() -> None:
    """
    The state is scaled by ``cfl / max(|u| + c_f)``, so the unscaled fastest wave is.

    ``cfl`` over the scale of the field. A box crossed at that speed in ``t = 0.2`` takes
    ``0.2 * cells * max(|u| + c_f) / cfl`` steps, which is what the case authors.
    """
    run_cfg = compose_case("compressible_mhd/blast_wave")
    ic = BlastWaveIC(cfl=extra(present(run_cfg.simulation.initial_conditions), "cfl"))
    cells = 256
    _, _, _, field = blast_wave_primitives((cells, cells), GAMMA, ic, NUMERIC)
    scale = float(field.norm(dim=0).max()) / ic.field_strength

    steps = 0.2 * cells * (ic.cfl / scale) / ic.cfl

    assert run_cfg.simulation.discretization.temporal.grid == pytest.approx(
        steps, rel=0.01
    )
