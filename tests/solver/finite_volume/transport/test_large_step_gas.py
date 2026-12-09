# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A gas on the semi-Lagrangian transport at a step of more than one cell, with the
realizability limiter (`neurde/solver/finite_volume/transport/realizability.py`,
``RealizabilityLimiter.first_order``).

One Rusanov step keeps a cell in the set only while the wave speed of the cells, times
the step, over the cell width is at most one half. A longer step falls back to the mean
flux of Rusanov steps that each keep that bound. What is pinned: the shock that the
unlimited read refuses is stepped at every Courant number, the books of a periodic box
are those of the start whatever the step, and a sweep of one cell at most is the single
Rusanov step.
"""

from __future__ import annotations

import pytest
import torch
from neurde.initialization.state import initial_state
from neurde.reference.riemann.euler_1d import exact_riemann
from neurde.solver.finite_volume.transport.semi_lagrangian import (
    SemiLagrangianTransport,
)
from tests.physics_schemes.compressible_mhd.test_compressible_mhd import (
    SL_CASE,
    finite_volume_fields,
    population_totals,
)
from tests.solver.finite_volume.transport.test_flux_read import sine_wave
from tests.support.cases import compose_case
from tests.support.finite_volume_solver import finite_volume_solver, invoke_step
from tests.support.solvers import build_finite_volume, solver_default_dtype

NX = 64
STEPS = 60
LEFT, RIGHT = (1.0, 1.0), (0.125, 0.1)
"""The ``(density, pressure)`` of the two sides of a tube whose gas is at the
temperature of the lattice."""


def shock_box(cfl: float, *, limited: bool) -> tuple[int, dict[str, float]]:
    """
    Step the Mach 8 sine wave ``STEPS`` steps at the CFL number
    *cfl*, with the limiter or without it.

    Returns:
        The number of steps taken before a refusal (``STEPS`` when none), and what the
        box held: the density bounds and the relative change of the totals of the mass and
        the energy populations.
    """
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (
                f"++case.discretization.spatial.grid=[{NX},4]",
                f"++case.discretization.spatial.length=[1.0,{4 / NX}]",
                "++case.physics.parameters.relaxation_excess=0.02",
                "++case.physics.parameters.cleaning_speed=0.0",
                f"++case.solver.cfl={cfl}",
                "++case.solver.transport.reconstruction=mp5",
            ),
            sine_wave(NX, 8.0),
            SL_CASE,
        )
        transport = solver.transport
        assert isinstance(transport, SemiLagrangianTransport)
        if not limited:
            transport.flux_read.limiter = None
        before = population_totals(fields, solver)
        for step in range(STEPS):
            fields, accepted = invoke_step(solver, fields)
            if not accepted:
                return step, {}
        after = population_totals(fields, solver)
    density = fields.observables["density"]
    return STEPS, {
        "min": float(density.min()),
        "max": float(density.max()),
        "mass": float((after["ft"] / before["ft"] - 1.0).abs().max()),
        "energy": float((after["gt"] / before["gt"] - 1.0).abs().max()),
    }


@pytest.mark.parametrize("cfl", [2.0, 3.0])
def test_the_shock_the_unlimited_read_refuses_is_stepped_at_a_large_step(
    cfl: float,
) -> None:
    """A Mach 8 sine wave steepening on 64 by 4 cells: without the limiter the step is
    refused before the 60 are taken, with it all 60 are taken and the density stays
    positive and finite."""
    assert shock_box(cfl, limited=False)[0] < STEPS

    steps, box = shock_box(cfl, limited=True)

    assert steps == STEPS
    assert box["min"] > 0.0
    assert box["max"] < 20.0


@pytest.mark.parametrize("cfl", [2.0, 3.0])
def test_a_periodic_box_keeps_its_mass_and_energy_through_the_limited_steps(
    cfl: float,
) -> None:
    """
    The limiter blends fluxes, so what leaves one cell enters its neighbour: the totals
    of the mass and energy populations of the periodic box are those of the start to
    1e-9 after 60 steps.

    The drift is the roundoff of bursts in the shock cell, where the
    stored populations differ from the equilibrium by up to 7e4 in a cell of mass 1 (the
    trapezoid at ``tau / dt = 0.02`` multiplies a departure by about -0.92 a step). The
    bursts and the drift follow the CFL number, in the step that moves the stored offset
    and in the one that does not: CFL 1.5 to 3 gave a worst drift of 1e-14 to 6e-12 without
    the move (a burst of 7e4 at CFL 2.7) and 2e-15 to 2.4e-10 with it.
    """
    _, box = shock_box(cfl, limited=True)

    assert box["mass"] < 1e-9
    assert box["energy"] < 1e-9


def sod_error(cfl: float, cells: int = 100, time: float = 0.15) -> float:
    """The mean error of the density of a Sod tube at the temperature of the lattice
    against the exact Riemann solution at *time*, over its mean density."""
    run_cfg = compose_case(
        "sod/default",
        [
            f"case.discretization.spatial.grid=[{cells}]",
            "~case.solver.transport",
            f"case.solver.cfl={cfl}",
            "++case.solver.transport={type: semi_lagrangian, reconstruction: mp5}",
            f"case.discretization.temporal.length={time}",
            "case.discretization.temporal.grid=100000",
        ],
    )
    solver = finite_volume_solver(build_finite_volume(run_cfg))
    with torch.no_grad(), solver_default_dtype(solver):
        fields = solver.seed_populations_from_observables(
            initial_state(
                solver,
                run_cfg,
                lambda x: {
                    "density": torch.where(x < 0.5, LEFT[0], RIGHT[0]),
                    "velocity": torch.zeros_like(x),
                    "pressure": torch.where(x < 0.5, LEFT[1], RIGHT[1]),
                },
            )
        )
        final = solver(fields, pred_length=None, save_results=False)
    reached = float(final.observables["time"].flatten()[0])
    x = (torch.arange(cells, dtype=torch.float64) + 0.5) / cells
    exact = exact_riemann(
        LEFT[0], 0.0, LEFT[1], RIGHT[0], 0.0, RIGHT[1], 1.4, x, 0.5, reached
    )
    assert exact is not None
    density = final.observables["density"][0, 0].double()
    assert bool(torch.isfinite(density).all())
    return float((density - exact["density"]).abs().mean() / exact["density"].mean())


def test_a_sweep_of_one_cell_takes_the_single_rusanov_step_as_its_first_order_flux() -> (
    None
):
    """The density error of the tube at CFL 1 is 2.7e-2, where Rusanov steps in its place
    give 4e-2 to 7e-2."""
    assert sod_error(1.0) == pytest.approx(2.69e-2, rel=2e-2)
