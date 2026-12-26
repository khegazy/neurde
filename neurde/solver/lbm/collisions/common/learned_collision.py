# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define LearnedCollision, the base of every collision with trained weights.

It holds the one constructor of the learned collisions: the checkpoints, the precision
and the feature normalization. The base of each collision type extends it together with
the collision that the type computes, such as
:class:`~neurde.solver.lbm.collisions.entropic.entropic.LearnedEntropicBGK`. A collision
method runs its network, and calls ``feature_normalize`` before it and
``feature_denormalize`` after it. The methods whose network reads one cell at a time share
:func:`run_per_cell`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, override

import torch
from torch import Tensor, nn

from neurde.checkpoints.component import ComponentCheckpoints
from neurde.checkpoints.interface import component_interface
from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.common.base_collision import CollisionConfigBase
from neurde.config.common.lattice import LatticeConfig
from neurde.context.precision import PrecisionPolicy
from neurde.normalization.scheme import normalization_class
from neurde.simulation.flops import add_simulation_flops
from neurde.solver.base.learned import LearnedComponent
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


class LearnedCollision[ConfigT: CollisionConfigBase](
    LearnedComponent, BaseCollision[ConfigT]
):
    """
    A collision with trained weights.

    The base of a collision type extends the class and the collision of the type, in that
    order, so that the constructor of the type runs. A config with a
    ``feature_normalization`` gives the model its ``feature_norm``.

    Args:
        config: The configuration of the collision.
        context: The run's context.
        logger: The process log of the run.
        lattices: The velocity sets of the populations, by label.
        lattice_config: The configuration of the lattice, which the checkpoints record.
        site: Where the collision keeps its checkpoints. The default keeps none.
    """

    output_channels: ClassVar[int | None] = None
    """
    The number of channels that the network writes for ``feature_denormalize``.

    ``None`` for a collision type that does not denormalize what its network writes.
    """

    def __init__(
        self,
        config: ConfigT,
        *,
        context: NeurdeContext,
        logger: NeurdeProcessLog,
        lattices: Mapping[str, Lattice] | None = None,
        lattice_config: LatticeConfig,
        site: CheckpointSite = NO_CHECKPOINTS,
    ) -> None:
        super().__init__(config, context=context, logger=logger, lattices=lattices)
        self.checkpoints = ComponentCheckpoints(
            self,
            site=site,
            model_config=config,
            lattice_config=lattice_config,
            interface=component_interface(
                config, lattice_config, name="collision", exempt=config.INTERFACE_EXEMPT
            ),
        )
        self.precision = PrecisionPolicy(physics=self.numeric.dtype)
        # The config forbids unknown keys, so only a config class without the field
        # reaches the default.
        feature_normalization = getattr(config, "feature_normalization", None)
        if feature_normalization is not None:
            self.build_feature_norm(
                feature_normalization,
                channels=self.input_feature_channels(),
                output_channels=self.denormalized_channels(config),
            )
        self.to(self.numeric.device)

    @classmethod
    def denormalized_channels(cls, config: CollisionConfigBase) -> int | None:
        """
        Return the number of output channels that the model denormalizes.

        Args:
            config: The configuration of the collision.

        Returns:
            :attr:`output_channels`, or ``None`` when the config switches the
            denormalization off (``denormalize_output``) or has no such key.
        """
        return (
            cls.output_channels
            if getattr(config, "denormalize_output", False)
            else None
        )

    @classmethod
    @override
    def check_filter(cls, config: CollisionConfigBase) -> None:
        """
        Refuse a filter beside a feature normalization that couples the cells.

        The statistics of a batch would be those of the acting cells, and of no cell when
        none acts.

        Args:
            config: The ``collision:`` block.

        Raises:
            ValueError: If the filter and the ``feature_normalization`` of *config* do not
                go together, or for the reasons of :meth:`BaseCollision.check_filter`.
        """
        super().check_filter(config)
        features = getattr(config, "feature_normalization", None)
        if (
            config.filter is not None
            and features is not None
            and normalization_class(features).couples_cells
        ):
            raise ValueError(
                f"feature_normalization.type={features.type!r} computes its statistics "
                "over the cells of each call, so it takes no filter: use a scheme with "
                "frozen statistics, or drop the filter"
            )

    @override
    def arm_network(self, policy: PrecisionPolicy) -> None:
        """
        Cast the network to the network dtype of the policy.

        The normalizations act on the physics side of the network. They stay in the
        physics dtype, and so do the buffers that the collision holds itself, such as the
        moment matrices of KBC's split.
        """
        # A cast to the network dtype and back would round the statistics, so the buffers
        # from before it are put back.
        statistics = {
            name: buffer
            for name, buffer in self.named_buffers()
            if name.startswith(("feature_norm.", "data_normalizations."))
        }
        self.to(dtype=policy.network)
        for name, buffer in statistics.items():
            owner, _, leaf = name.rpartition(".")
            setattr(self.get_submodule(owner), leaf, buffer)
        for name, buffer in self.named_buffers(recurse=False):
            if buffer.is_floating_point():
                setattr(self, name, buffer.to(dtype=policy.physics))


def run_per_cell(
    collision: LearnedCollision[Any],
    network: nn.Module,
    features: Tensor,
    *,
    flops: str,
) -> Tensor:
    """
    Run a network that acts on the features of one cell at a time.

    The network runs in the network dtype of the collision. Its FLOPs are counted on the
    cells it ran on.

    Args:
        collision: The collision that holds the network.
        network: The network, which maps ``(cells, C)`` rows to rows whose first column is
            the output.
        features: The normalized features, shape ``(B, C, *cells)``: the whole grid, or
            the gathered ``(1, C, n, 1, ...)`` acting cells.
        flops: The key the network's FLOPs are counted under.

    Returns:
        The output of each cell, shape ``(B, 1, *cells)``, in the dtype the network wrote.
    """
    rows = torch.movedim(features, 1, -1).reshape(-1, features.shape[1])
    rows = rows.to(device=collision.numeric.device, dtype=collision.precision.network)
    with collision.network_autocast():
        out = network(rows)
    add_simulation_flops(
        collision, flops, collision.network_flops(max(1, rows.shape[0]))
    )
    return out[:, 0].reshape(features.shape[0], 1, *features.shape[2:])
