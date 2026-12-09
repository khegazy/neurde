# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""A porous medium on the finite-volume step, built and stepped for a test."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from neurde.initialization.context import InitializeContext
from neurde.initialization.loader import stage_boundary
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from tests.support.cases import compose_case
from tests.support.porous import edge_porosity, porosity_file
from tests.support.solvers import build_finite_volume, recorded, solver_default_dtype

if TYPE_CHECKING:
    from pathlib import Path

    from neurde.config.run_models import NeurdeRunConfig
    from neurde.solver.base import BaseSolver

CASE = "testing/finite_volume_weakly_compressible_2d"
DTYPE = torch.float64
CFL_STEP = 0.15
"""The size of a step of the case, in lattice times (what ``cfl`` takes of a cell)."""


def steps_for(horizon: float) -> int:
    """The accepted steps that reach *horizon* lattice times."""
    return int(horizon / CFL_STEP) + 1


def porosity_ramp(n: int, width: float = 4.0) -> np.ndarray:
    """``(n, n)``: a medium whose porosity falls from 0.9 to 0.4 over *width* cells,
    uniform along the second axis."""
    return np.ones((n, n)) * edge_porosity(n, width)[:, None]


def medium_run(
    tmp_path: Path, field: np.ndarray, *overrides: str, horizon: float = 0.0
) -> tuple[BaseSolver, NeurdeRunConfig]:
    """A built finite-volume solver and its run for the case over the porosity *field* ``(nx,
    ny)``, as long as *horizon* lattice times."""
    nx, ny = field.shape
    path = porosity_file(tmp_path / "porosity.h5", field)
    run_cfg = compose_case(
        CASE,
        [
            f"++case.discretization.spatial.grid=[{nx},{ny}]",
            f"++case.discretization.spatial.length=[{nx}.0,{ny}.0]",
            f"++case.discretization.temporal.grid={steps_for(horizon)}",
            f"++case.porous_medium={{path: {path}}}",
            *overrides,
        ],
    )
    return build_finite_volume(run_cfg), run_cfg


def rolled(
    solver: BaseSolver,
    run_cfg: NeurdeRunConfig,
    state: dict[str, torch.Tensor],
    steps: int,
) -> tuple[float, dict[str, torch.Tensor]]:
    """The time reached and the state *steps* accepted steps from the stated *state*, in
    the variables a case states it in, with the case's periodic boundary staged (what
    ``rollout_from_observables`` leaves out)."""
    solver = kinetic_solver_of(solver)
    assert isinstance(solver, FiniteVolumeSolver)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = solver.make_fields(
            observables=solver.to_solver_units(dict(state)), units="lattice"
        )
        fields = stage_boundary(
            fields, InitializeContext.from_run(run_cfg, None), solver=solver
        )
        fields = solver.seed_populations_from_observables(fields)
        forecast = solver(
            fields, pred_length=steps, save_results=False, record_observables=["time"]
        )
        return float(forecast.observables["time"].flatten()[-1]), recorded(
            solver.recorded(forecast)
        )[1]


def state_of(
    solver: FiniteVolumeSolver,
    porosity: np.ndarray,
    *,
    pressure: np.ndarray | float = 0.0,
    velocity: np.ndarray | float = 0.0,
) -> dict[str, torch.Tensor]:
    """A stated state over *porosity* ``(nx, ny)``: the fluid's *pressure* (a field or
    uniform) as the LBM's density ``rho_0 + eps p / c_s^2``, and the superficial
    *velocity* (a ``(2, nx, ny)`` field or the same along the first axis)."""
    temperature = float(solver.lattice.reference_temperature)
    eps = torch.tensor(porosity, dtype=DTYPE)[None, None]
    fluid_pressure = torch.as_tensor(pressure, dtype=DTYPE) * torch.ones_like(eps)
    stated = torch.zeros(1, 2, *porosity.shape, dtype=DTYPE)
    if isinstance(velocity, np.ndarray):
        stated += torch.as_tensor(velocity, dtype=DTYPE)
    else:
        stated[:, 0] = velocity
    density = 1.0 + eps * fluid_pressure / temperature
    return {
        "density": density,
        "velocity": stated,
        "pressure": fluid_pressure,
        "temperature": torch.full_like(density, temperature),
    }
