# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The context of one staging evaluation: time step, lattices and centering.

``ForceBuildContext`` holds the time step, the two lattices and the force centering. It holds what the population-source kernels read from the solver, as
plain values. The applicator and the staging module both use it, so it lives in its own
file. A home in either one would make the other import it, and ``applicator.py`` already
imports ``staging.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from neurde.config.components.forcing import ForceCentering
from neurde.kinetic.contracts import GradPopulationContract

if TYPE_CHECKING:
    from neurde.lattice import Lattice
    from neurde.solver.finite_volume.solver import FiniteVolumeSolver


@dataclass(frozen=True, slots=True)
class ForceBuildContext:
    """
    The physics and lattice values for one staging evaluation.

    Args:
        dt: The step of the evaluation, in solver units.
        lattice_f: The lattice of the ``f`` populations.
        lattice_g: The lattice of the ``g`` populations.
        centering: The time centering of the force.
    """

    dt: float
    lattice_f: Lattice
    lattice_g: Lattice
    centering: ForceCentering

    @classmethod
    def from_solver(
        cls,
        solver: FiniteVolumeSolver,
        *,
        dt: float,
        centering: ForceCentering,
    ) -> ForceBuildContext:
        """
        Build the context from the lattices of the solver's kinetics.

        Args:
            solver: The finite-volume solver.
            dt: The step of the evaluation, in solver units.
            centering: The time centering of the force.

        Returns:
            The context.
        """
        kinetics = solver.kinetics
        return cls(
            dt=dt,
            lattice_f=kinetics.lattice_for(GradPopulationContract.F),
            lattice_g=kinetics.lattice_for(GradPopulationContract.G),
            centering=centering,
        )


__all__ = ["ForceBuildContext"]
