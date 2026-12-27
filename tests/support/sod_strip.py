# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The sod strip: a 16 x 4 shock tube for tests of how an observable-only start enters a rollout.

Small enough to step in milliseconds, and compressible, so that a unit system makes
every conversion factor (density, viscosity, the equation-of-state temperature) bite.
The strip is built on its own grid rather than the case's; the Riemann states are the
case's own, as an observable-only initial condition would return them.
"""

from __future__ import annotations

import torch
from neurde.config.common.normalization import (
    NoNormalizationConfig,
    NormalizationConfigBase,
)
from neurde.config.components.riemann import RiemannIC
from neurde.config.physics.compressible_fluids import CompressibleFluidsParameters
from neurde.fields import Fields
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from tests.support.assertions import present
from tests.support.cases import (
    CASE_SOD_SUBSONIC,
    apply_unit_system,
    compose_case,
    parameters_of,
    set_spatial_grid,
)
from tests.support.solvers import build_solver

STRIP_GRID = (16, 4)


def sod_strip(
    *,
    data_normalization: NormalizationConfigBase | None = None,
    steps: int = 4,
    unit_system: str | None = None,
    density: float = 1.0,
) -> BaseSolver:
    """
    A solver for the sod strip, in lattice units unless *unit_system* is named.

    *data_normalization* is the solver's, none by default; *density* is the free density gauge
    of a physical *unit_system*. The case authors a lattice viscosity, so under a gauge
    it is re-expressed in the declared units (``C_mu = mass L^(2-D) / t`` is just the
    density gauge with length and time pinned to 1): otherwise the run would be a
    different physical problem, not the same one in other units.
    """
    run_cfg = compose_case(CASE_SOD_SUBSONIC)
    run_cfg.data_normalization = data_normalization or NoNormalizationConfig()
    set_spatial_grid(run_cfg.simulation.discretization, list(STRIP_GRID))
    run_cfg.simulation.discretization.spatial.set_resolution(1.0)
    run_cfg.simulation.discretization.temporal.set_steps(steps)
    run_cfg.simulation.discretization.temporal.set_resolution(1.0)
    if unit_system is not None:
        apply_unit_system(run_cfg, system=unit_system, density=density)
        parameters = parameters_of(run_cfg, CompressibleFluidsParameters)
        if parameters.dynamic_viscosity is not None:
            parameters.dynamic_viscosity = parameters.dynamic_viscosity * density
    return build_solver(run_cfg)[0]


def sod_strip_observables(solver: BaseSolver) -> dict[str, torch.Tensor]:
    """
    The strip's observable state as an observable-only initial condition returns it: in case units.

    The case authors lattice-valued Riemann states, so under a physical unit system the
    same state is expressed by multiplying each field by its own factor. Handing over
    unconverted lattice numbers instead would read a lattice temperature of ~287 where
    ~1/3 was meant, one violently supersonic step from negative densities: not a harder
    test but a meaningless one.
    """
    problem = RiemannIC.model_validate(
        present(
            compose_case(CASE_SOD_SUBSONIC).simulation.initial_conditions
        ).model_extra
    )
    device, dtype = solver.numeric.device, solver.numeric.dtype
    shape = (1, 1, *STRIP_GRID)
    density = torch.ones(shape, device=device, dtype=dtype)
    temperature = torch.ones(shape, device=device, dtype=dtype)
    velocity = torch.zeros(
        (1, len(STRIP_GRID), *STRIP_GRID), device=device, dtype=dtype
    )
    split = STRIP_GRID[0] // 2 + 1
    density[0, 0, :split] = problem.left.density
    density[0, 0, split:] = problem.right.density
    temperature[0, 0, :split] = present(problem.left.temperature)
    temperature[0, 0, split:] = present(problem.right.temperature)
    state = {"density": density, "velocity": velocity, "temperature": temperature}
    return {
        name: value * present(solver.context.units[name].factor)
        for name, value in state.items()
    }


def sod_strip_fields(
    solver: BaseSolver,
    *,
    dists: dict[str, torch.Tensor] | None = None,
    observables: dict[str, torch.Tensor] | None = None,
    units: str | None = None,
) -> Fields:
    """
    A carrier on the strip: the observable-only state by default, or the given parts.

    *units* tags the carrier with the frame its numbers are in; left out, the carrier
    is in the case's units.
    """
    return kinetic_solver_of(solver).make_fields(
        dists=dists or {},
        mesoscopic={},
        observables=(
            observables if observables is not None else sod_strip_observables(solver)
        ),
        units=units,
    )
