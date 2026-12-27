# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold FullyLearned, the base of the collisions that a network computes whole.

A realization replaces the relaxation of the populations that its config names
(``populations``) by a network, and writes ``forward``. The base is not registered; each realization registers under
``("learned", <method>)``, such as
:class:`~neurde.solver.lbm.collisions.learned.corbetta.Corbetta`.
"""

from __future__ import annotations

from typing import ClassVar

from neurde.config.collisions.learned.learned_collisions import FullyLearnedCollision
from neurde.kinetic.populations import Relaxes
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.solver.lbm.collisions.common.learned_collision import (
    LearnedCollision,
)


class FullyLearned[ConfigT: FullyLearnedCollision](
    LearnedCollision[ConfigT], BaseCollision[ConfigT]
):
    """
    A collision that a network computes whole, for the populations its config names.

    The network does not read the relaxation time, so what the solver adds to the time
    scale does not reach it. A subgrid closure and the scale of an entropic collision are
    two such additions. The corrections of the physics after the collision still reach
    it. Its applied time scale is therefore the ``tau`` before the collision
    (:meth:`BaseCollision.collision_time_scale`). The solver relaxes a population that
    ``config.populations`` leaves out by the case's collision
    (``LBMSolver.case_collision``).

    Args:
        config: The configuration of the collision.
        context: The run's context.
        logger: The process log of the run.
        lattices: The velocity sets of the populations, by label.
        lattice_config: The configuration of the lattice, which the checkpoints record.
        site: Where the collision keeps its checkpoints. The default keeps none.
    """

    relaxes: Relaxes = "unsigned"
    """
    The collision relaxes unsigned scalar populations.

    The solver checks each label of ``config.populations`` against it.
    """

    accepts_filter: ClassVar[bool] = True
    """
    A fully learned collision accepts a filter when its network acts cell by cell: a cell
    outside the acting cells takes the BGK collide.
    """
