# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The typed context and the typed result of a group's ``initialize(solver, ctx)`` hook.

`InitializeContext` is what a hook receives beside the solver. `InitializeResult` is
what it returns. Both are frozen dataclasses.

The registry in `hooks.py`, the loader, the painters and `reference.py` all import them.
They are separate from `hooks.py` so that a painter does not import the hook registry.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from neurde.config.common.boundary_conditions import BoundaryConditions
from neurde.config.common.discretization import (
    DiscretizationConfig,
    resolve_discretization,
)
from neurde.config.components.physics import PhysicsConfig
from neurde.config.plain import to_plain_value
from neurde.config.run_models import SolverRunConfig
from neurde.fields import Fields

if TYPE_CHECKING:
    from torch import Tensor

    from neurde.solver.base import KineticSolver

InitialPopulationCorrector = Callable[
    ["KineticSolver", Mapping[str, "Tensor"]],
    Mapping[str, "Tensor"],
]
"""
A case callback that builds the non-equilibrium population corrections.

The signature matches the ``population_corrector`` that an initializer registers, with
the block bound: ``(solver, observables)``. It takes the lattice-frame observables and
returns ``{dist_label: correction}``. The solver consumes it once, in
:meth:`~neurde.solver.base.KineticSolver.seed_populations_from_observables`, in place of
the consistent initialization.
"""


@dataclass(frozen=True, slots=True)
class InitializeResult:
    """
    What an initialize hook hands to the runtime.

    The loader binds the initializer's registered ``population_corrector`` when the hook
    does not supply one.

    Args:
        fields: The painted carrier. For an analytic LBM case it holds the observables only.
        population_corrector: The analytic seed correction
            that replaces the consistent initialization. `None` means the hook supplies none.
    """

    fields: Fields
    population_corrector: InitialPopulationCorrector | None = None


@dataclass(frozen=True, slots=True)
class InitializeContext:
    """
    The facts of the case that an initialize hook receives beside the solver.

    Build it with :meth:`from_run` from a composed `SolverRunConfig`. The
    ``initial_conditions`` block is not a field to read. The hook declares the keys it
    takes, and the loader hands it the block validated against them (see
    :mod:`neurde.initialization.hooks`).

    Args:
        case_id: The Hydra case id. The loader looks the hook up by it.
        group: The group of the case, a directory of ``simulations/``. `None` when the
            case has no group.
        discretization: The discretization of the run.
        physics: The physics config of the case.
        boundary_conditions: The boundary conditions of the case. Every case declares
            them, and a synthetic pretrain case does so with
            ``/boundary_conditions: periodic_*``.
        authored_initial_conditions: The ``initial_conditions`` block as the case file
            states it. The loader validates it. A hook never reads it.
        N_simulations: The number of simulations in the batch.
        require_faces: Whether the solver needs the per-axis face map of the boundary.
            It is true for a finite-volume run.
    """

    case_id: str
    group: str | None
    discretization: DiscretizationConfig
    physics: PhysicsConfig
    boundary_conditions: BoundaryConditions
    authored_initial_conditions: Mapping[str, Any]
    N_simulations: int
    require_faces: bool

    @property
    def physics_reference(self) -> Mapping[str, Any]:
        """The authored ``physics.parameters.reference`` block, or an empty mapping."""
        authored = to_plain_value(self.physics.parameters) or {}
        return authored.get("reference", {})

    @classmethod
    def from_run(
        cls,
        run_cfg: SolverRunConfig,
        discretization: DiscretizationConfig | None = None,
    ) -> InitializeContext:
        """
        Build the context from a composed Hydra run, LBM or the finite-volume solver.

        The method does not validate the run. The compose spine checks it
        (:func:`~neurde.runtime.run_checks.check_run_against_registries`).

        Args:
            run_cfg: The composed run config.
            discretization: The discretization to use. `None` takes the one of the case.

        Returns:
            The context of the case.
        """
        finite_volume = run_cfg.simulation.solver.type == "finite_volume"

        disc = (
            discretization
            if discretization is not None
            else run_cfg.simulation.discretization
        )
        # A case whose grid the preprocessing has not derived has no initial state.
        resolve_discretization(disc).spatial.require_grid()

        ic = (
            to_plain_value(run_cfg.simulation.initial_conditions)
            if run_cfg.simulation.initial_conditions is not None
            else {}
        )
        if not isinstance(ic, dict):
            ic = {}

        return cls(
            case_id=run_cfg.simulation.id,
            group=run_cfg.simulation.group,
            discretization=disc,
            physics=run_cfg.simulation.physics,
            boundary_conditions=run_cfg.simulation.boundary_conditions,
            authored_initial_conditions=ic,
            N_simulations=run_cfg.simulation.N_simulations,
            require_faces=finite_volume,
        )


__all__ = [
    "InitializeContext",
    "InitializeResult",
    "InitialPopulationCorrector",
]
