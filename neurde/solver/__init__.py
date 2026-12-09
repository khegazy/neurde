# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Look up a solver class by its type name.

A *solver* advances a carrier by one step: collide, stream, project. A
The solver is also the host of its run. It holds the units the run converts through, the
grid the run resolved onto, the recorder and the rollout. :func:`neurde.build_solver`
builds the context, asks the class that this lookup returns for the solver and binds the
solver to the run.

The ``finite_volume`` type names :class:`~neurde.solver.finite_volume.solver.FiniteVolumeSolver`.
Its transport and reconstruction come from ``case.solver`` (``docs/finite-volume/solver.qmd``).
Every family is built the same way. The class of a family states what the family needs
beyond the context (:meth:`~neurde.solver.base.solver.BaseSolver.from_run`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NoReturn

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.components.solver import SolverConfig
from neurde.config.hashing import get_config_hash
from neurde.config.plugins import ensure_package_plugins, unknown_tag_message
from neurde.solver.registry import SOLVER_REGISTRY, register_solver

if TYPE_CHECKING:
    from neurde.config.common.lattice import LatticeConfig
    from neurde.config.components.plots import PlotsConfig
    from neurde.config.components.training import ComponentTrainConfig
    from neurde.config.run_models import SolverRunConfig
    from neurde.context.context import NeurdeContext
    from neurde.logging import NeurdeProcessLog
    from neurde.obstacles.case_obstacles import CaseObstacles
    from neurde.runtime.distributed.process import ProcessConfig
    from neurde.solver.base.solver import BaseSolver
    from neurde.utils.fs import PathLike

__all__ = [
    "SOLVER_REGISTRY",
    "get_solver_class",
    "register_solver",
]


def _raise_unknown_solver_type(solver_type: str | None) -> NoReturn:
    raise ValueError(unknown_tag_message("solver type", solver_type, SOLVER_REGISTRY))


def get_solver_class(solver_config: SolverConfig) -> type[BaseSolver]:
    """
    Return the class that builds the solver of a case's ``solver`` block.

    The first call imports every solver module through ``plugins.py``. An unregistered
    type raises ``ValueError`` with the list of registered names.

    Args:
        solver_config: The case's solver block. Its ``type`` is the registry key.

    Returns:
        The class registered under that type. For the surrogate family it is the network
        that the model block names
        (:meth:`~neurde.solver.base.solver.BaseSolver.class_for`).
    """
    ensure_package_plugins(__name__)
    solver_cls = SOLVER_REGISTRY.get(solver_config.type)
    if solver_cls is None:
        _raise_unknown_solver_type(solver_config.type)
    return solver_cls.class_for(solver_config)
