# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The base classes of the solvers and the contract that they speak.

The base classes are in :mod:`~neurde.solver.base.solver` and
:mod:`~neurde.solver.base.kinetic_solver`. The contract is in
:mod:`~neurde.solver.base.protocols`. :class:`BaseSolver` is family-neutral. It holds the
context and the clock. It also holds the time-stepping policy, the grid bookkeeping and
the hooks of the rollout loop. :class:`KineticSolver` adds the velocity set, the physics
and the collide/advect trial template. LBM and the finite-volume solver use that template. Learned
surrogates (:mod:`neurde.solver.surrogate`) subclass the base only and implement
:meth:`~BaseSolver.step` directly.
"""

from neurde.solver.base.kinetic_solver import KineticSolver
from neurde.solver.base.solver import BaseSolver

__all__ = ["BaseSolver", "KineticSolver"]
