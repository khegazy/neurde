# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold KBCMLP, the learned KBC collision that predicts ``gamma`` with a dense network.

The realization registers as ``("KBC", "mlp")``. Each network architecture has its own
file under ``learned/``, and ``collisions/plugins.py`` imports this one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.kbc.learned.mlp import KBCMLPCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.fields import Fields
from neurde.simulation.flop_formulas import dense_net_flops
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.solver.lbm.collisions.common.learned_collision import (
    LearnedCollision,
    run_per_cell,
)
from neurde.solver.lbm.collisions.kbc.kbc import KBC
from neurde.utils.ml.layers import (
    DenseNet,
    bound_to_interval,
    resolve_layer_widths,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_collision("KBC", method="mlp")
class KBCMLP(LearnedCollision[KBCMLPCollision], KBC[KBCMLPCollision]):
    """
    The KBC collision that predicts ``gamma`` of each cell with an MLP.

    The network acts on the features of one cell at a time, in every acting cell. It is built
    after the feature normalization, as the entropic MLP is, so a fixed seed gives the
    weights that the entropic MLP has on the same features.

    Args:
        config: The configuration of the MLP.
        context: The run's context.
        logger: The process log of the run.
        lattices: The lattice of each population, by label. It must hold ``F``.
        lattice_config: The configuration of the lattice, which the checkpoints record.
        site: Where the collision keeps its checkpoints. The default keeps none.
    """

    compile_targets: ClassVar[tuple[str, ...]] = ("mlp_model",)

    builds_features_in_collide: ClassVar[bool] = True
    """The features are built after the split, which fixes the rounding of the gradients."""

    supports_autocast = True

    mlp_model: DenseNet

    def __init__(
        self,
        config: KBCMLPCollision,
        *,
        context: NeurdeContext,
        logger: NeurdeProcessLog,
        lattices: Mapping[str, Lattice] | None = None,
        lattice_config: LatticeConfig,
        site: CheckpointSite = NO_CHECKPOINTS,
    ) -> None:
        super().__init__(
            config,
            context=context,
            logger=logger,
            lattices=lattices,
            lattice_config=lattice_config,
            site=site,
        )
        self.mlp_model = DenseNet(
            config.layer_widths,
            config.activation,
            output_activation=config.output_activation,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
            input_dim=self.input_feature_channels(),
        )

    @override
    def entropic_scale(
        self,
        fields: Fields,
        *,
        features: torch.Tensor | None,
        cells: torch.Tensor | None,
    ) -> None:
        """
        Write ``gamma`` as ``entropic_scale``, from the MLP output of the features.

        With a filter or a run mask the gamma of the network is kept in the acting cells
        only (:meth:`acting_cells`). The feature normalization and the network run on
        what :meth:`gather_acting` gives: the acting cells alone, or every cell with
        zero features outside the acting cells, so that a solid cell cannot make the
        gradients non-finite. The others take the closed-form ``gamma`` with the
        contraction bound (:meth:`~KBC.bounded_gamma`).

        Args:
            fields: The run's fields. The method also adds the FLOPs of the network.
            features: Ignored. The method builds the features here, after the split
                (:attr:`builds_features_in_collide`).
            cells: The acting cells, or ``None`` for every cell.
        """
        features = self.build_features(fields)
        features = self.feature_normalize(
            self.gather_acting(features, cells, 0.0),
            cells=self.gather_acting(cells, cells),
        )
        y = run_per_cell(self, self.mlp_model, features, flops="collision/kbc_mlp")
        delta = self.feature_denormalize(y)
        gamma = bound_to_interval(delta, *self.config.scale_bounds)
        fields.mesoscopic["entropic_scale"] = self.scatter_acting(
            gamma, cells, 0.0 if cells is None else self.bounded_gamma(fields)
        )

    @override
    def network_flops(self, n_cells: int) -> int:
        """The FLOPs of the dense network on *n_cells* cells."""
        widths = resolve_layer_widths(
            self.config.layer_widths, self.input_feature_channels()
        )
        return dense_net_flops(widths, n_samples=n_cells)
