# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The loader that paints a case's initial state with the hook its group registers.

The function that a group registers for a case paints its initial state
(:mod:`neurde.initialization.hooks`)::

    initialize(solver, ctx) -> InitializeResult

This file is separate from `hooks.py`. It imports the finite-volume solver at run time to stage
the boundary, and the registration layer does not.

``ctx.case_id`` is the Hydra case id, such as ``default`` or ``subsonic``. The loader
looks the hook up by it. ``ctx.group`` is the group of the case, the directory of
``simulations/`` that holds it. The boundary conditions are on
``ctx.boundary_conditions``, which every case requires.
:func:`stage_boundary` and :func:`load_initialize` stage them onto the solver. The hook
receives its ``initial_conditions`` block validated against the model it declares.
"""

from __future__ import annotations

import types
from collections.abc import Callable
from typing import TYPE_CHECKING

from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.components.initial_conditions import InitialConditions
from neurde.config.project import case_group, load_group_module
from neurde.config.run_models import SolverRunConfig
from neurde.fields import Fields
from neurde.initialization.context import InitializeContext, InitializeResult
from neurde.initialization.hooks import initializer_for
from neurde.physics_schemes.base.freestream import (
    freestream_context_from_parameters,
)
from neurde.solver.finite_volume.boundaries.resolution import (
    resolve_finite_volume_axis_map,
)
from neurde.solver.finite_volume.boundaries.state import BoundaryState
from neurde.solver.finite_volume.solver import FiniteVolumeSolver

if TYPE_CHECKING:
    from neurde.solver.base import KineticSolver

type InitializeFn = Callable[[KineticSolver, InitializeContext], InitializeResult]


def stage_boundary(
    fields: Fields,
    ctx: InitializeContext,
    *,
    solver: KineticSolver,
) -> Fields:
    """
    Give the solver the configuration of its domain boundary.

    The configuration lives on the solver and not on the carrier. It is what the case
    asked for. The step reads it and never writes it, and nothing downstream of a step
    wants it back. A finite-volume run (``ctx.require_faces=True``) resolves the per-axis face
    map and stages it. An LBM solver builds its boundary objects from the case at
    construction, so there is nothing to stage. The freestream observables of
    ``type: inlet`` come from the live ``parameters`` of the solver, after the freestream
    closure, and the dimension of the physics comes from the grid of the solver.

    Args:
        fields: The painted carrier.
        ctx: The initialize context of the case.
        solver: The solver to stage the boundary on.

    Returns:
        *fields*, unchanged.

    Raises:
        ValueError: If ``ctx.require_faces`` is true and the boundary conditions are
            empty.
    """
    source = ctx.boundary_conditions
    faces = None
    if source.is_empty:
        if ctx.require_faces:
            raise ValueError("boundary_conditions must be a non-empty mapping.")
    elif ctx.require_faces:
        dimension = solver.context.grid.physical_dimension
        freestream = freestream_context_from_parameters(
            solver.physics.physics_parameters, spatial_dim=dimension
        )
        faces = resolve_finite_volume_axis_map(
            source, spatial_dim=dimension, freestream=freestream
        )
    if isinstance(solver, FiniteVolumeSolver) and faces is not None:
        solver.boundary = BoundaryState(faces)
    return fields


def load_initialize(module: types.ModuleType) -> InitializeFn:
    """
    Return the initial-state function of a group's ``initialize.py``.

    The returned function picks the initializer that the module registers for
    ``ctx.case_id`` (see :mod:`neurde.initialization.hooks`). It runs the initializer on
    the validated ``initial_conditions`` block. After the hook returns, it stages the
    boundary of the solver from ``ctx``. A case that the module registers nothing for is
    an error. The message lists what the module registers.

    Args:
        module: The ``initialize.py`` of a case group.

    Returns:
        A function from a solver and an initialize context to an `InitializeResult`.
    """

    def initialize(solver: KineticSolver, ctx: InitializeContext) -> InitializeResult:
        result = initializer_for(module, ctx.case_id)(solver, ctx)
        fields = stage_boundary(result.fields, ctx, solver=solver)
        return InitializeResult(
            fields=fields, population_corrector=result.population_corrector
        )

    return initialize


def run_initialize(
    solver: KineticSolver,
    run_cfg: SolverRunConfig,
    discretization: DiscretizationConfig | None,
) -> InitializeResult:
    """
    Run ``simulations/<group>/initialize.py`` for a run, LBM or finite-volume.

    Args:
        solver: The solver of the run.
        run_cfg: The composed run config.
        discretization: The discretization to use. `None` takes the one of the case.

    Returns:
        The painted fields and the population corrector.

    Raises:
        ValueError: If the case has no group.
    """
    if not run_cfg.simulation.group:
        raise ValueError(
            f"case {run_cfg.simulation.id!r} has no group, so there is no "
            "simulations/<group>/initialize.py to paint its initial state"
        )
    initialize = load_initialize(
        load_group_module(case_group(run_cfg.simulation_name), "initialize")
    )
    return initialize(solver, InitializeContext.from_run(run_cfg, discretization))


def case_initial_conditions(
    run_cfg: SolverRunConfig, discretization: DiscretizationConfig | None
) -> InitialConditions:
    """
    Return the ``initial_conditions`` block as its initializer's model.

    Args:
        run_cfg: The composed run config.
        discretization: The discretization to use. `None` takes the one of the case.

    Returns:
        The validated block.

    Raises:
        ValueError: If the case has no group.
    """
    if not run_cfg.simulation.group:
        raise ValueError(
            f"case {run_cfg.simulation.id!r} has no group, so there is no "
            "simulations/<group>/initialize.py declaring its initial_conditions"
        )
    module = load_group_module(case_group(run_cfg.simulation_name), "initialize")
    ctx = InitializeContext.from_run(run_cfg, discretization)
    return initializer_for(module, ctx.case_id).validate(
        ctx.authored_initial_conditions, case=ctx.case_id
    )


__all__ = [
    "InitializeFn",
    "case_initial_conditions",
    "load_initialize",
    "run_initialize",
    "stage_boundary",
]
