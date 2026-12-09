# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A periodic shear wave on a finite-volume transport, and how fast it decays.

A transverse wave ``u_x = a sin(k y)`` on a uniform gas decays at ``nu k^2`` of the Navier-Stokes
equations; what a transport adds to that is its numerical dissipation. The decay rate is read
from the amplitude of the wave at two times (so that the start-up lag drops out), as a multiple
of ``nu k^2``: one is exact.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from neurde.initialization.context import InitializeContext
from neurde.initialization.loader import stage_boundary
from neurde.simulation.rollout_results import forecast_on
from tests.support.cases import compose_case
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import build_finite_volume, solver_default_dtype

CELL = 1.0 / 64
"""The width of a cell of the box: the viscosity and the wavenumber are in units of it."""


def shear_decay_ratio(
    transport: Sequence[str] = (),
    *,
    cells: int = 24,
    viscosity: float = 4e-4,
    amplitude: float = 0.02,
    flow: float = 0.0,
    temperature: float = 1.0,
    steps: tuple[int, int] = (20, 80),
) -> float:
    """
    The decay rate of a shear wave of one wavelength over *cells* cells, in units of
    ``viscosity k^2``, between the two step counts *steps*, with the overrides
    *transport* (the case is ``testing/finite_volume_2d_uniform``, 8 cells across the wave).

    *flow* is a mean velocity along the wave's own direction of velocity and
    *temperature* the gas's.
    """
    nx = 8
    length = cells * CELL
    rows = (torch.arange(cells, dtype=torch.float64) + 0.5) / cells
    observed: list[tuple[float, float]] = []
    for count in steps:
        run_cfg = compose_case(
            "testing/finite_volume_2d_uniform",
            [
                f"case.discretization.spatial.grid=[{nx},{cells}]",
                f"case.discretization.spatial.length=[{nx * CELL},{length}]",
                f"++case.discretization.temporal.grid={count}",
                f"case.physics.parameters.dynamic_viscosity={viscosity}",
                *transport,
            ],
        )
        ones = torch.ones(1, 1, nx, cells, dtype=torch.float64)
        velocity = torch.zeros(1, 2, nx, cells, dtype=torch.float64)
        velocity[:, 0] = amplitude * torch.sin(2 * math.pi * rows).view(1, cells)
        velocity[:, 1] = flow
        solver = build_finite_volume(run_cfg)
        solver = finite_volume_solver(solver)
        with solver_default_dtype(solver), torch.no_grad():
            fields = solver.initialize_from_primitives(
                {
                    "density": ones,
                    "velocity": velocity,
                    "temperature": temperature * ones,
                }
            )
            stage_boundary(fields, InitializeContext.from_run(run_cfg), solver=solver)
            fields = solver.seed_populations_from_observables(fields)
            recorded = forecast_on(
                solver(fields, pred_length=count, save_results=False)
            )[1]
        wave = recorded["velocity"][0, 0].mean(dim=0)
        cosine = (wave * torch.cos(2 * math.pi * rows)).sum() * 2 / cells
        sine = (wave * torch.sin(2 * math.pi * rows)).sum() * 2 / cells
        observed.append((float(recorded["time"]), float(torch.hypot(cosine, sine))))
    (t1, a1), (t2, a2) = observed
    wavenumber = 2 * math.pi / length
    return -math.log(a2 / a1) / (t2 - t1) / (viscosity * wavenumber**2)
