# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define LearnedEquilibrium, the ``learned_equilibrium`` closure.

It builds the input features, runs an ``EquilibriumMethod`` and gives the equilibrium
populations with an ``EquilibriumRenormalization``.

The file is separate from ``numeric/``. The closure is a checkpointed, compiled network
component that runs under autocast, and the closed-form equilibria are none of these.
Training, mixed precision and the FLOP counter import it.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, override

import torch

from neurde.calculators import ChannelDims
from neurde.checkpoints.component import ComponentCheckpoints
from neurde.checkpoints.interface import component_interface
from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.learned_closure import LearnedClosure
from neurde.context.precision import PrecisionPolicy
from neurde.equilibrium_closures.base_equilibrium import (
    BaseEquilibrium,
)
from neurde.equilibrium_closures.registry import register_equilibrium
from neurde.fields import Fields
from neurde.simulation.flop_formulas import learned_closure_forward_flops
from neurde.simulation.flops import add_simulation_flops
from neurde.simulation.statistics import RenormalizationStats
from neurde.solver.base.compile_layout import CompileLayout
from neurde.solver.base.learned import LearnedComponent
from neurde.utils.ml.layers import resolve_method_config_layer_widths
from neurde.utils.newton.warm_start import BULK

from .method import EquilibriumMethod
from .registry import get_equilibrium_method
from .renormalization import get_equilibrium_renormalization

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog
    from neurde.physics_schemes.base.physics import BasePhysics
    from neurde.simulation.metrics import PendingSample
    from neurde.utils.newton.warm_start import LambdaWarmStart


@register_equilibrium("learned_equilibrium")
class LearnedEquilibrium(LearnedComponent, BaseEquilibrium[LearnedClosure]):
    """
    The learned equilibrium: a method followed by a renormalization.

    The method is an ``EquilibriumMethod`` and the renormalization is an
    ``EquilibriumRenormalization``. The ``type`` of the method block and the
    ``renormalization.form`` of the config select them. The ``vector_2`` output layout
    takes a form that states ``vector_layout``, with no correction. An unknown method or
    form raises ``ValueError``.

    The equilibrium is cell-local when the method is and the input features are pointwise
    (``cell_local`` of the method, ``pointwise`` of the input spec). A fixed region then
    asks it for its own cells and not for the grid.

    Args:
        population_label: Label of the population that the equilibrium belongs to.
        model_config: The learned closure config.
        lattice_config: Config that the constructor builds the lattice from when
            *lattice* is ``None``.
        lattice: A built lattice to share. ``None`` builds one from *lattice_config*.
        logger: The process logger.
        context: The run's context.
        equilibrium_key: Key in ``fields.dists`` that ``equilibrium`` writes. ``None``
            selects ``{label}eq``.
        site: Where the equilibrium keeps its checkpoints. The default keeps none.
        physics: The physics that states the moment method of the population. A form or
            a correction that needs a moment refuses ``None``.

    Attributes:
        supports_autocast: True. The network body runs in an autocast region.
        renormalization_name: The name of the renormalization form.
        output_layout: The output layout of the method, from the config.
        method: The method, or the ``torch.compile`` wrapper that replaces it. The type
            checker sees a function and the run sees a module.
        renormalization: The renormalization, or its ``torch.compile`` wrapper.
    """

    supports_autocast = True
    renormalization_name: str
    output_layout: str
    method: Any
    renormalization: Any
    _method_eager: EquilibriumMethod[Any] | None
    """
    The eager method, once ``method`` holds the compiled module.

    ``apply_model_compile`` replaces ``method`` with the compiled module. ``__init__``
    sets this attribute and no class default does, because a default would shadow the
    submodule that ``nn.Module.__setattr__`` registers under this name.
    """
    _renormalization_eager: torch.nn.Module | None

    def __init__(
        self,
        population_label: str,
        model_config: LearnedClosure,
        lattice_config: LatticeConfig,
        lattice: Lattice | None = None,
        *,
        logger: NeurdeProcessLog,
        context: NeurdeContext,
        equilibrium_key: str | None = None,
        site: CheckpointSite = NO_CHECKPOINTS,
        physics: BasePhysics[Any] | None = None,
    ) -> None:
        super().__init__(
            population_label=population_label,
            model_config=model_config,
            lattice_config=lattice_config,
            lattice=lattice,
            logger=logger,
            context=context,
            equilibrium_key=equilibrium_key,
        )
        self.checkpoints = ComponentCheckpoints(
            self,
            site=site,
            model_config=self.model_config,
            lattice_config=lattice_config,
            interface=component_interface(
                self.model_config, lattice_config, name=population_label
            ),
        )
        renormalization = self.model_config.renormalization
        self.renormalization_name = renormalization.form
        self.output_layout = self.model_config.output_layout

        method_cls = get_equilibrium_method(self.model_config.method.type)
        resolved_method_config = resolve_method_config_layer_widths(
            self.model_config.method,
            input_feature_channels=self.input_feature_channels(),
            spatial_dim=self.context.grid.D,
        )
        method = method_cls(
            model_config=resolved_method_config,
            n_dims=self.context.grid.D,
            numeric=self.numeric,
            input_feature_channels=self.input_feature_channels(),
        )
        method.initialize_for_renormalization(self.renormalization_name)
        self.method = method
        self.cell_local = method.cell_local and self.input_spec.pointwise

        form = get_equilibrium_renormalization(self.renormalization_name)
        if self.output_layout == "vector_2" and (
            not form.vector_layout or renormalization.correct
        ):
            raise ValueError(
                "the vector_2 output layout takes a renormalization form with "
                f"vector_layout and no correction, not {self.renormalization_name!r} "
                f"with correct={list(renormalization.correct)}"
            )
        moment = None
        if physics is not None and self.label in physics.populations.labels:
            name = physics.populations.named(self.label).moment
            moment = None if name is None else getattr(physics, name)
        self.renormalization = form(
            lattice=self.lattice,
            physics_parameters=self.physics_parameters,
            numeric=self.numeric,
            label=self.label,
            moment=moment,
            correct=renormalization.correct,
        )
        self._method_eager = None
        self._renormalization_eager = None
        self.precision = PrecisionPolicy(physics=self.numeric.dtype)

    def input_feature_channels(self) -> int:
        """
        Return the number of channels of the concatenated input feature tensor.

        Returns:
            The channel count that the input spec gives for this lattice and grid.
        """
        return self.input_spec.feature_channels(
            ChannelDims(D=self.context.grid.D, Q=self.lattice.Q)
        )

    def build_features(self, fields: Fields) -> torch.Tensor:
        """
        Build the network input from the configured populations and observables.

        Args:
            fields: The carrier that the input spec reads.

        Returns:
            The input features, concatenated along the channel axis, shape
            ``(B, C, *spatial)``.
        """
        return self.input_spec.build_features(
            fields,
            solver=self,
            parameters=self.physics_parameters,
            component="learned closure",
        )

    @property
    def eager_method(self) -> EquilibriumMethod[Any]:
        """
        The method as built, whether or not ``method`` is compiled.

        ``method`` itself until the compile. After it, ``method`` is the compiled
        wrapper and this property is the module under it.
        """
        eager = self._method_eager
        return self.method if eager is None else eager

    @override
    def compile_core(self) -> CompileLayout:
        """
        Replace the method and the renormalization with their compiled modules.

        The eager modules stay beside them (:attr:`eager_method`). A full
        ``model.compile()`` would wrap ``forward``. Its dict featurization blows up
        VRAM, so ``forward`` stays eager. Compiling again recompiles the eager modules
        and not the wrappers.

        Returns:
            The compile layout, which names the arm ``learned_equilibrium`` and the
            compiled ``method`` and ``renormalization``.
        """
        if self._method_eager is None:
            self._method_eager = self.method
        if self._renormalization_eager is None:
            self._renormalization_eager = self.renormalization
        self.method = torch.compile(self._method_eager)
        self.renormalization = torch.compile(self._renormalization_eager)
        return CompileLayout(
            arm="learned_equilibrium", compiled=["method", "renormalization"]
        )

    @override
    def arm_network(self, policy: PrecisionPolicy) -> None:
        """
        Move the method to the network dtype of a precision policy.

        The renormalization stays in the dtype of the physics. So ``exp``, softmax and
        the moment projection keep their full range and precision.

        Args:
            policy: The precision policy.
        """
        self.eager_method.arm(policy.network)

    def equilibrium(
        self, fields: Fields, *, warm_start: str | LambdaWarmStart | None = BULK
    ) -> None:
        """
        Compute the learned equilibrium and write it to ``fields.dists``.

        The method builds the features and runs the network inside the autocast region,
        with the features cast to the network dtype. It then casts the raw output to the
        dtype of the physics and renormalizes outside the autocast region, because the
        renormalization is physics. It writes the populations to ``equilibrium_key``. It
        adds the FLOP count of the network.

        Args:
            fields: The carrier. The method reads its observables and writes its
                populations in place.
            warm_start: Ignored. A network has no solve.

        Raises:
            NotImplementedError: If the cells' links are not the lattice's own links. A
                learned equilibrium has no input for a medium whose sound speed varies
                from cell to cell.
        """
        del warm_start
        if not self.context.grid.link_frame.has_unit_links:
            raise NotImplementedError(
                "a learned equilibrium is trained on the lattice's own links; it has "
                "no input for a medium whose sound speed varies from cell to cell"
            )
        features = self.build_features(fields)
        observables = fields.observables
        features_m = features.to(dtype=self.precision.network)
        with self.network_autocast():
            raw_output = self.method(
                features_m,
                self.lattice.velocities,
                self.context.grid.D,
            )

        # The renormalization is physics: never inside the autocast region.
        raw_phys = raw_output.to(dtype=self.numeric.dtype)
        fields.dists[self.equilibrium_key] = self.renormalization(raw_phys, observables)
        spatial_shape = tuple(features.shape[2:])
        batch_size = features.shape[0]
        n_points = batch_size * math.prod(spatial_shape)
        flops, _suffix, _extras = learned_closure_forward_flops(
            self.model_config,
            n_spatial_points=n_points,
            spatial_shape=spatial_shape,
            batch_size=batch_size,
            lattice_q=self.lattice.Q,
            spatial_dim=self.context.grid.D,
        )
        add_simulation_flops(self, f"equilibrium/{self.label}/learned_closure", flops)

    @override
    def step_diagnostics(self, fields: Fields) -> PendingSample | None:
        """
        Return how negative a corrected equilibrium is, over all its values.

        Args:
            fields: The carrier, after the step.

        Returns:
            The pending sample, or ``None`` for a config that corrects no moment.
        """
        if not self.model_config.renormalization.correct:
            return None
        populations = fields.dists[self.equilibrium_key].to(torch.float64)
        return RenormalizationStats.pending(
            torch.stack(
                [
                    (populations < 0).to(torch.float64).mean(),
                    (-populations).clamp_min(0.0).max(),
                ]
            )
        )
