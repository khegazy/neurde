# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold LearnedCollision, the learned collision of one population, as a component.

The component holds the network of
:mod:`~neurde.solver.lbm.collisions.learned.relaxation` with its weights and its
checkpoint files. It also holds the call that the solver makes in place of the collision
of the case.

The LBM solver (``neurde/solver/lbm/solver.py``) builds one component for each population
that ``model.collision`` names. The class is not a :class:`BaseCollision` and has no
registry entry. A separate file keeps the checkpoint and solver parts apart from the pure
network in ``relaxation.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import torch

from neurde.checkpoints.component import ComponentCheckpoints
from neurde.checkpoints.interface import component_interface
from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.learned.corbetta import CorbettaCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.learned_collision import learned_collision_name
from neurde.context.context import NeurdeContext
from neurde.context.precision import PrecisionPolicy
from neurde.fields import Fields
from neurde.solver.base.compile_layout import CompileLayout
from neurde.solver.base.learned import LearnedComponent
from neurde.solver.lbm.collisions.learned.relaxation import LearnedRelaxation

if TYPE_CHECKING:
    from neurde.logging import NeurdeProcessLog


class LearnedCollision(LearnedComponent):
    """
    The learned collision of the population *label*.

    It relaxes the population as the collision of the case would. It reads
    ``fields.dists[label]`` and writes ``fields.dists[f"{label}_collided"]``. The network
    does not read the relaxation time. So what the solver adds to the time scale does not
    reach it. A subgrid closure and the stability scale are two such additions. The
    corrections of the physics after the collision still reach it.

    Args:
        label: The label of the population that the collision relaxes.
        model_config: The configuration of the learned collision.
        lattice_config: The configuration of the lattice.
        nodes: The velocities of the velocity set, shift included, shape ``(Q, D)``.
        conserve_momentum: Whether the collision conserves the momentum as well as the
            sum of the populations.
        context: The run's context.
        logger: The process log of the run.
        site: Where the component keeps its checkpoints. The default keeps none.
    """

    supports_autocast = False
    """
    Whether the network can run under autocast. It cannot.

    The correction that restores the moments is the part that reduced precision would
    spoil. So the network stays in the dtype of the run.
    """

    def __init__(
        self,
        label: str,
        model_config: CorbettaCollision,
        lattice_config: LatticeConfig,
        *,
        nodes: torch.Tensor,
        conserve_momentum: bool,
        context: NeurdeContext,
        logger: NeurdeProcessLog,
        site: CheckpointSite = NO_CHECKPOINTS,
    ) -> None:
        super().__init__(context=context, logger=logger)
        self.label = label
        self.model_config = model_config
        self.network = LearnedRelaxation(
            nodes,
            numeric=self.numeric,
            conserve_momentum=conserve_momentum,
            hidden=model_config.hidden,
            activation=model_config.activation,
            bias=model_config.bias,
            softmax=model_config.softmax,
            correct=model_config.correct,
            symmetrize=model_config.symmetrize,
        )
        self.checkpoints = ComponentCheckpoints(
            self,
            site=site,
            model_config=model_config,
            lattice_config=lattice_config,
            interface=component_interface(
                model_config, lattice_config, name=learned_collision_name(label)
            ),
        )
        self.precision = PrecisionPolicy(physics=self.numeric.dtype)
        self.compile_layout = None
        self.to(self.numeric.device)

    def forward(self, fields: Fields, *, dist_label: str) -> None:
        """
        Collide the population *dist_label* in ``fields``.

        Args:
            fields: The run's fields. The method writes ``{dist_label}_collided`` to
                ``fields.dists``.
            dist_label: The label of the population to collide. It must equal the label
                of the component.

        Raises:
            ValueError: If *dist_label* is not the label of the component.
        """
        if dist_label != self.label:
            raise ValueError(
                f"the learned collision of {self.label} was asked to collide {dist_label}"
            )
        fields.dists[f"{dist_label}_collided"] = self.network(fields.dists[dist_label])

    @override
    def arm_network(self, policy: PrecisionPolicy) -> None:
        raise NotImplementedError("a learned collision keeps the run's precision")

    @override
    def compile_core(self) -> CompileLayout:
        raise NotImplementedError(
            "a learned collision is compiled inside the solver's step, not on its own"
        )
