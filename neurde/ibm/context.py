# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The solver-neutral setup context of the continuum IBM markers.

``IBMSetupContext`` carries what a continuum IBM manager needs before assembly. These
are the population labels, the mass observable, the energy label, the physics name and
the domain decomposition.

``ibm.manager`` and both solver subclasses of the manager (LBM and the finite-volume solver) share the
context. It is a separate file because ``neurde.ibm`` cannot import the solvers. The
solver types appear only under ``TYPE_CHECKING``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neurde.runtime.distributed.layout import DomainDecomposition
    from neurde.solver.finite_volume.solver import FiniteVolumeSolver
    from neurde.solver.lbm.solver import LBMSolver
    from neurde.units.table import Units


@dataclass(frozen=True)
class IBMSetupContext:
    """
    The solver data that a continuum IBM manager reads before assembly.

    Args:
        dist_labels: The labels of the populations of the solver.
        mass_observable: The observable that the physics conserves. The body force and the mass
            return read it.
        energy_label: The label of the population that carries the energy. ``None``
            means the physics has no energy population.
        physics_name: The class name of the physics, or ``unknown`` when the solver has
            none.
        domain_decomposition: The domain decomposition of the run. ``None`` means the
            run has none.
        units: The units table of the run. It converts what an obstacle states (a wall
            temperature, a spin, a flux) from the case's units to lattice units.
    """

    dist_labels: tuple[str, ...]
    mass_observable: str
    energy_label: str | None
    physics_name: str
    domain_decomposition: DomainDecomposition | None
    units: Units

    @classmethod
    def from_solver(cls, solver: LBMSolver | FiniteVolumeSolver) -> IBMSetupContext:
        """
        Read the setup context from a solver.

        Args:
            solver: The LBM or the finite-volume solver that owns the manager.

        Returns:
            The context with the labels, the mass observable, the energy label and the
            layout and the units of the solver.
        """
        physics = getattr(solver, "physics", None)
        physics_name = type(physics).__name__ if physics is not None else "unknown"
        return cls(
            dist_labels=solver.dist_labels,
            mass_observable=solver.physics.populations.mass_observable,
            energy_label=solver.physics.populations.energy_label,
            physics_name=physics_name,
            domain_decomposition=solver.context.layout,
            units=solver.context.units,
        )
