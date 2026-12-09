# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A semi-Lagrangian step of more than one cell on shallow water
(`neurde/solver/finite_volume/transport/flux_read.py`, ``FluxRead.cells_swept``).

Shallow water holds one population on the nodes of its lattice and has no realizability
limiter, so it takes a step of more than one cell. The tests state what holds: the books
of a box whose cells ride very different fluids, and the speed and the decay of a wave,
and its invariance under a uniform current. The gas has a limiter and is refused
(``test_flux_read.py``).
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.solver.finite_volume.transport import SemiLagrangianTransport
from tests.support.assertions import narrow
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import build_finite_volume, solver_default_dtype

TRANSPORT = (
    "~case.solver.transport",
    "++case.solver.transport={type: semi_lagrangian, reconstruction: mp5}",
)
DEEP_DAM = ("case.initial_conditions.amplitude=3.0",)
"""A band four times as deep as the rest: the fluid between the two moves at half the
celerity of the shallow side."""


def stepped(
    case: str, cfl: float, time: float, *overrides: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """
    Run *case* on the semi-Lagrangian transport to *time* at the CFL number *cfl*.

    Returns:
        The height and the velocity at the start and at the end, and the cells that a node
        sweeps at most.
    """
    run_cfg = compose_case(
        case,
        (
            *TRANSPORT,
            f"case.solver.cfl={cfl}",
            f"case.discretization.temporal.length={time}",
            "case.discretization.temporal.grid=100000",
            *overrides,
        ),
    )
    solver = finite_volume_solver(build_finite_volume(run_cfg))
    with torch.no_grad(), solver_default_dtype(solver):
        start = initial_fields(run_cfg, solver)
        height, velocity = (
            start.observables["height"].clone(),
            start.observables["velocity"].clone(),
        )
        final = solver(start, pred_length=None, save_results=False)
    swept = narrow(solver.transport, SemiLagrangianTransport).flux_read.cells_swept
    return (
        height,
        velocity,
        final.observables["height"],
        final.observables["velocity"],
        swept,
    )


def wave_mode(height: torch.Tensor) -> complex:
    """The first Fourier mode of the height along the first axis."""
    return complex(torch.fft.rfft(height[0, 0].mean(dim=-1))[1])


@pytest.mark.parametrize("cfl", [1.5, 2.0, 3.0])
def test_a_box_of_very_different_fluids_keeps_its_mass_and_its_momentum(
    cfl: float,
) -> None:
    """A dam break four times as deep as its surroundings, stepped at ``cfl`` cells: the
    flux of a face is one number for both cells it joins, so the mass and the momentum
    of the periodic box are those of the start to roundoff."""
    height0, velocity0, height, velocity, swept = stepped(
        "shallow_water/finite_volume_dam", cfl, 6.0, *DEEP_DAM
    )

    assert swept == math.ceil(cfl)
    assert float(velocity.abs().max()) > 0.2, "the fluids must differ"
    torch.testing.assert_close(height.sum(), height0.sum(), rtol=1e-12, atol=0.0)
    torch.testing.assert_close(
        (height * velocity).sum(),
        (height0 * velocity0).sum(),
        rtol=0.0,
        atol=1e-9 * float(height.sum()),
    )


def test_a_sound_wave_has_the_same_amplitude_at_a_step_of_two_cells() -> None:
    """The mode of a sound wave after 60 time units, in the amplitude it has at 0.5
    cells a step (within 1 % at CFL 2: the same viscous decay and the same celerity)."""
    small = stepped("shallow_water/finite_volume_wave", 0.5, 60.0)
    large = stepped("shallow_water/finite_volume_wave", 2.0, 60.0)

    assert large[4] == 2
    assert abs(wave_mode(large[2])) / abs(wave_mode(small[2])) == pytest.approx(
        1.0, abs=1e-2
    )
    assert wave_mode(large[2]).real * wave_mode(small[2]).real > 0.0, "the same phase"


def test_a_wave_on_a_uniform_current_decays_as_it_does_at_rest_at_a_step_of_two_cells() -> (
    None
):
    """A uniform current moves every cell by the same velocity: the amplitude of the mode
    is that at rest, to 1e-3."""
    rest = stepped("shallow_water/finite_volume_wave", 2.0, 60.0)
    current = stepped(
        "shallow_water/finite_volume_wave",
        2.0,
        60.0,
        "case.initial_conditions.u_bg=0.15",
    )

    assert abs(wave_mode(current[2])) / abs(wave_mode(rest[2])) == pytest.approx(
        1.0, abs=1e-3
    )
