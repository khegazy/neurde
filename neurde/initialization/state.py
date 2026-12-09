# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The initial state of a run written in Python, in one call for any solver family.

`initial_state` is the library path for code that holds a solver. It is separate
from `loader.py` because `run_initialize` there runs the hook that a case group
registers. `neurde.public` lists `initial_state`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from neurde.initialization.context import InitializeContext
from neurde.initialization.loader import stage_boundary
from neurde.initialization.primitives import paint_observables
from neurde.simulation.access import kinetic_solver_of

if TYPE_CHECKING:
    import torch

    from neurde.config.run_models import SolverRunConfig
    from neurde.fields import Fields
    from neurde.solver.base import BaseSolver


def initial_state(
    solver: BaseSolver,
    run_cfg: SolverRunConfig,
    observables: Callable[..., Mapping[str, torch.Tensor | float]],
) -> Fields:
    """
    Return the state a solver starts from, as *observables* describes it.

    Use it as ``solver(initial_state(solver, run_cfg, observables), pred_length=...)``.

    *observables* is a function of the cell centres, with one argument per axis. Each
    argument is a 1D tensor of the centres along that axis, as long as the axis, and
    not a grid. A state in two or more dimensions makes the grids first, so that each
    field has shape ``(*grid)``. Start the function with
    ``x, y = torch.meshgrid(x, y, indexing="ij")``, or with
    :func:`~neurde.initialization.primitives.box_fractions`, which also divides the
    centres by the box lengths. The function returns the observables of the physics by name
    (see :func:`~neurde.initialization.primitives.paint_observables`). Nothing else is needed
    before stepping. The domain boundary is staged on the solver, and the populations
    are seeded from the observables when the rollout starts.

    Args:
        solver: The solver to start.
        run_cfg: The config that the solver was built from.
        observables: The function of the cell centres that returns the observables by name.

    Returns:
        The fields of the initial state.
    """
    solver = kinetic_solver_of(solver)
    context = InitializeContext.from_run(run_cfg)
    return stage_boundary(
        paint_observables(solver, context, observables), context, solver=solver
    )


__all__ = ["initial_state"]
