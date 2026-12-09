# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Find the solver, the lattice or the checkpoints inside whatever model a caller holds.

Trainers, evaluators and case initializers import these functions, so none of them
unwraps ``DistributedDataParallel`` itself. The file sits above the solver families
because it names the LBM solver and the kinetic solver, which a lower layer cannot do.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torch.nn.parallel import DistributedDataParallel

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.checkpoints.component import ComponentCheckpoints
    from neurde.equilibrium_closures.base_equilibrium import BaseEquilibrium
    from neurde.lattice.lattice import Lattice
    from neurde.solver.base import BaseSolver, KineticSolver
    from neurde.solver.lbm.checkpoints import LBMCheckpoints
    from neurde.solver.lbm.collisions.common.base_stabilizer import BaseStabilizer

    type ModelCore = BaseSolver | BaseEquilibrium[Any] | BaseStabilizer[Any]
    type CheckpointedCore = LBMCheckpoints | ComponentCheckpoints[Any]


def solver_of(model: DistributedNeurdeModel | BaseSolver) -> ModelCore:
    """
    Return the object that takes a step, through whatever is wrapped around it.

    A trainer, an evaluator or a compile helper can receive a solver or a solver inside
    ``DistributedDataParallel``. It can also receive a bare component that it trains on
    its own. All three want the same answer: the object that owns the lattice, the
    components and the step.

    Args:
        model: A solver, a solver inside ``DistributedDataParallel``, or a bare
            component.

    Returns:
        The solver, or the component itself when ``model`` is a bare component.

    Raises:
        TypeError: If ``model`` is a ``ModuleDict`` of components, which has no single
            solver.
    """
    from torch import nn

    core = model.module if isinstance(model, DistributedDataParallel) else model
    if isinstance(core, nn.ModuleDict):
        raise TypeError("a ModuleDict of components has no single solver")
    return core


def acts_on_clock(model: DistributedNeurdeModel | BaseSolver) -> bool:
    """
    Tell whether a model is a run that acts on the clock.

    The samples of a batch must share the clock of such a run
    (:attr:`~neurde.solver.base.solver.BaseSolver.acts_on_clock`).

    Args:
        model: The solver, or a solver inside ``DistributedDataParallel``.

    Returns:
        True for a solver that acts on the clock. False for any other model.
    """
    from neurde.solver.base import BaseSolver

    core = model.module if isinstance(model, DistributedDataParallel) else model
    return isinstance(core, BaseSolver) and core.acts_on_clock


def kinetic_solver_of(
    model: DistributedNeurdeModel | BaseSolver,
) -> KineticSolver:
    """
    Return the solver of a model when it steps on a velocity set.

    A case's initializer and verifier expect such a solver. :func:`solver_of` finds it
    first.

    Args:
        model: A solver, a solver inside ``DistributedDataParallel``, or a bare
            component.

    Returns:
        The solver that steps on a velocity set.

    Raises:
        TypeError: If the solver does not step on a velocity set.
    """
    from neurde.solver.base import KineticSolver

    core = solver_of(model)
    if not isinstance(core, KineticSolver):
        raise TypeError(f"{type(core).__name__} does not step on a velocity set")
    return core


def lattice_of(model: DistributedNeurdeModel | BaseSolver) -> Lattice:
    """
    Return the velocity set of a model.

    A surrogate that was never asked to project has no velocity set. :func:`solver_of`
    finds the solver first.

    Args:
        model: A solver, a solver inside ``DistributedDataParallel``, or a bare
            component.

    Returns:
        The lattice of the model's solver.

    Raises:
        ValueError: If the solver has no velocity set.
    """
    lattice = solver_of(model).lattice
    if lattice is None:
        raise ValueError(f"{type(solver_of(model)).__name__} has no velocity set")
    return lattice


def checkpoints_of(model: DistributedNeurdeModel | BaseSolver) -> CheckpointedCore:
    """
    Return the component checkpoints of a model.

    The checkpoints are those of its solver, or of the learned component that the model
    is. :func:`solver_of` finds the solver first.

    Args:
        model: A solver, a solver inside ``DistributedDataParallel``, or a bare
            component.

    Returns:
        The checkpoints of an LBM solver or of a learned component.

    Raises:
        TypeError: If the solver is neither of those and keeps no component checkpoints.
    """
    from neurde.solver.base.learned import LearnedComponent
    from neurde.solver.lbm.solver import LBMSolver

    core = solver_of(model)
    if not isinstance(core, LBMSolver | LearnedComponent):
        raise TypeError(f"{type(core).__name__} keeps no component checkpoints")
    return core.checkpoints


__all__ = ["checkpoints_of", "solver_of", "lattice_of", "kinetic_solver_of"]
