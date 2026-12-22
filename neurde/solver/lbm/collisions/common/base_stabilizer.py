# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define BaseStabilizer and LearnedStabilizer, the base classes of the stabilizers.

Every numeric and learned stabilizer subclasses them, and ``collision_registry.py``
imports :class:`BaseStabilizer`. They sit in ``common/`` because no one family owns them.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    ClassVar,
    override,
)

import torch
import torch.nn as nn

from neurde.calculators import ChannelDims
from neurde.checkpoints.component import ComponentCheckpoints
from neurde.checkpoints.interface import component_interface
from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.common.base_collision import CollisionConfigBase
from neurde.config.collisions.entropic.entropic import LearnedStabilizerConfig
from neurde.config.common.lattice import LatticeConfig
from neurde.context.precision import PrecisionPolicy
from neurde.fields import Fields
from neurde.fields.variables.catalog import VariableCatalog
from neurde.fields.variables.reads import ReadsVariables
from neurde.fields.variables.scoped import component_variables
from neurde.fields.variables.spec import VariableSpec, mesoscopic, population
from neurde.lattice import Lattice, get_lattice
from neurde.normalization import Normalize
from neurde.normalization.front_end import FeatureFrontEnd
from neurde.physics_schemes.base.physics_parameters import PhysicsParametersView
from neurde.simulation.metrics import PendingSample
from neurde.solver.base.compile_layout import CompileLayout
from neurde.solver.base.input_spec import (
    InputSpec,
    resolve_input_spec,
)
from neurde.solver.base.learned import LearnedComponent
from neurde.solver.lbm.collisions.common.chart import AlphaChart

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.logging import NeurdeProcessLog


class BaseStabilizer[ConfigT: CollisionConfigBase | LearnedStabilizerConfig](
    ReadsVariables, Normalize
):
    """
    The shared foundation of the stabilizers, numeric and learned.

    The class sets up the lattice and the input spec. A subclass
    implements :meth:`stabilizer` against :class:`~neurde.fields.Fields`. It changes the
    mesoscopic leaves in place. A model with trained weights is a
    :class:`LearnedStabilizer`.

    Args:
        model_config: The configuration of the stabilizer.
        lattice_config: The configuration of the lattice. The model builds its lattice
            from it when *lattice* is ``None``.
        lattice: The velocity set. ``None`` builds one from *lattice_config*.
        logger: The process log of the run.
        context: The run's context.
    """

    lattice: Lattice
    logger: NeurdeProcessLog
    model_config: ConfigT
    context: NeurdeContext
    physics_parameters: PhysicsParametersView
    input_spec: InputSpec
    field_catalog: VariableCatalog
    periodic: tuple[bool, ...]
    """
    The axes of the grid that wrap, one flag per spatial axis.

    A model that reads the neighbours of a cell uses it. Every axis wraps until the solver
    binds the axes of the domain (:meth:`bind_periodic_axes`).
    """

    def __init__(
        self,
        model_config: ConfigT,
        lattice_config: LatticeConfig,
        lattice: Lattice | None = None,
        *,
        logger: NeurdeProcessLog,
        context: NeurdeContext,
    ) -> None:
        super().__init__(context=context, logger=logger)
        self.model_config = model_config
        # Live view of the physics' parameters; frame conversion replaces the
        # frozen object, so a snapshot taken here would go stale.
        self.physics_parameters = PhysicsParametersView(context)

        # Setup Lattice  ######
        if lattice is not None:
            self.lattice = lattice
        else:
            self.lattice = get_lattice(lattice_config, self.numeric, logger=self.logger)
        self.periodic = (True,) * self.lattice.D
        # The networks below are sized from the run's grid, so this model declares
        # its units before building them.
        self.declare_units()

        self.input_spec = resolve_input_spec(self.model_config)

        observable_labels = tuple(
            dict.fromkeys(
                (
                    *self.input_spec.input_observables,
                    *self.physics_parameters.keys(),
                )
            )
        )
        self.field_catalog = type(self).scoped_variables(
            spatial_ndim=self.context.grid.D,
            dist_labels=self.input_spec.input_dists,
            observable_labels=observable_labels,
        )

        self.to(self.numeric.device)

    @classmethod
    def scoped_variables(
        cls,
        *,
        spatial_ndim: int,
        dist_labels: tuple[str, ...] | list[str],
        observable_labels: tuple[str, ...] | list[str] = (),
        mesoscopic_labels: tuple[str, ...] | list[str] = (),
    ) -> VariableCatalog:
        """
        Return the names that a model of this class can touch when it trains on its own.

        The model has no table of a run to declare against. The catalog holds what the
        model reads: the populations, the observables, the time scale that the collision
        leaves and the post-collision populations. It also holds what the model writes
        (:meth:`variables`). That is the scale, and a residual or an iteration count where
        the model reports one.

        Args:
            spatial_ndim: The number of spatial dimensions.
            dist_labels: The labels of the populations that the model reads.
            observable_labels: The labels of the observables that the model reads.
            mesoscopic_labels: The labels of mesoscopic variables to add to the
                ``time_scale`` and the momentum time scale.

        Returns:
            The catalog of the variables that the model reads and writes.
        """
        collided = tuple(
            population(f"{label}_collided", owner=cls.__name__, record=False)
            for label in dist_labels
            if not label.endswith("eq")
        )
        return component_variables(
            spatial_ndim=spatial_ndim,
            dist_labels=dist_labels,
            observable_labels=observable_labels,
            mesoscopic_labels=("time_scale", "momentum_time_scale", *mesoscopic_labels),
        ).with_variables(*collided, *cls.variables(spatial_ndim))

    @classmethod
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """
        Return the scale that every stabilizer produces, whatever it reads.

        A model that reports more than the scale declares the extra names itself. A
        residual and an iteration count are two examples.

        Args:
            D: The number of spatial dimensions. The scale is one value per cell for
                every ``D``.

        Returns:
            The specs of the variables, which hold ``stability_scale`` only.
        """
        del D  # the scale is one value per cell in every spatial dimension
        # One name, one quantity: the scale this step produced is also the warm
        # start the next step reads, so there is no separate carry to declare. The
        # owner is the base's, not the subclass's, so that members of a composite
        # declare the same variable.
        return (
            mesoscopic("stability_scale", owner=BaseStabilizer.__name__, record=True),
        )

    def filter(self, fields: Fields) -> torch.Tensor:
        """
        Return the mask of the cells where the stabilizer acts.

        The mask is true in every cell. A model with a filter in its config overrides the
        method.

        Args:
            fields: The run's fields.

        Returns:
            A boolean tensor of shape ``(batch, 1, *grid)``. It is true where the model
            predicts the scale.
        """
        # An input population may be one a calculator derives (a feature of ``F``,
        # not a name on the carrier): the grid is that of the first one stored.
        stored = [d for d in self.input_spec.input_dists if d in fields.dists]
        # A model that reads no population (it reads what a collision hands it) acts
        # on the grid of the populations there are.
        stored = stored or list(fields.dists)
        if stored:
            shape = list(fields.dists[stored[0]].shape)
        else:
            from neurde.solver.base.input_spec import shape_reference_tensor

            ref = shape_reference_tensor(
                fields.observables,
                input_observables=self.input_spec.input_observables,
                input_dists=self.input_spec.input_dists,
                dists=fields.dists,
            )
            shape = list(ref.shape)
        shape[1] = 1
        return torch.ones(shape, device=self.numeric.device, dtype=torch.bool)

    def stabilize(
        self,
        fields: Fields,
        *,
        features: torch.Tensor | None,
        mask: torch.Tensor,
    ) -> None:
        """
        Write the stabilizer outputs into ``fields`` in place.

        A subclass must set the mesoscopic leaves, at least ``stability_scale``. It reads
        the leaves of the last step as its warm start.

        Args:
            fields: The run's fields.
            features: The learned input, after the front end. ``None`` for a numeric
                model.
            mask: The cells where the model acts, from :meth:`filter`.

        Raises:
            NotImplementedError: Always. A subclass overrides the method.
        """
        raise NotImplementedError

    def step_diagnostics(self, fields: Fields) -> PendingSample | None:
        """
        Return how hard the model worked on this step, for the run's statistics.

        The sample stays on the device. The method reads the fields that the step wrote.
        It runs eagerly after the step, so it is not part of the compiled step. The
        default reports nothing. The entropic model reports its Newton solve instead.

        Args:
            fields: The run's fields, after the step.

        Returns:
            The pending sample, or ``None`` when the model reports none.
        """
        del fields
        return None

    def bind_periodic_axes(self, periodic_axes: frozenset[int]) -> None:
        """
        Tell the model which axes of the grid wrap.

        A model that reads the neighbours of a cell takes this (:attr:`periodic`).

        Args:
            periodic_axes: The indices of the grid axes that are periodic.
        """
        self.periodic = tuple(axis in periodic_axes for axis in range(self.lattice.D))

    def forward(
        self,
        fields: Fields,
        *,
        state_equilibrium: torch.Tensor | None = None,
    ) -> None:
        """
        Write the stability scale on *fields*, inside the bracket of this model.

        A force shifts the observables that the equilibrium of the collision is built from. The
        half steps of a mass or force source do this. So ``Feq - F`` carries a moment
        defect of half the source. An entropy balance would read the defect as
        nonequilibrium. An ELBM path length and a learned stability scale are two such
        balances. The caller that has the equilibrium of the moments of the populations
        hands it in as *state_equilibrium*. The step then sees it in place of the ``Feq``
        of the collision. Afterwards the method puts the ``Feq`` of the carrier back, for
        the collision to relax toward.

        Args:
            fields: The run's fields.
            state_equilibrium: The equilibrium of the moments of the populations, or
                ``None`` to use ``Feq`` of the carrier.
        """
        collision_equilibrium = (
            fields.dists["Feq"] if state_equilibrium is not None else None
        )
        if state_equilibrium is not None:
            fields.dists["Feq"] = state_equilibrium
        try:
            applied = self.normalize(fields)
            try:
                self._stabilizer_step(fields)
            finally:
                self.denormalize(fields, applied)
        finally:
            if collision_equilibrium is not None:
                fields.dists["Feq"] = collision_equilibrium

    def _stabilizer_step(self, fields: Fields) -> None:
        mask = self.filter(fields)
        self.stabilize(fields, features=None, mask=mask)


class LearnedStabilizer[ConfigT: LearnedStabilizerConfig](
    LearnedComponent, BaseStabilizer[ConfigT]
):
    """
    A stabilizer that predicts its scale from the learned-input features.

    Its input goes through a frozen front end and its output through a chart. Both are
    fitted to a train split before the first step. The network between them belongs to
    the subclass, which writes it in :meth:`predict_scale`.

    Args:
        model_config: The configuration of the learned stabilizer.
        lattice_config: The configuration of the lattice. The model builds its lattice
            from it when *lattice* is ``None``.
        lattice: The velocity set. ``None`` builds one from *lattice_config*.
        site: Where the model keeps its checkpoints. The default keeps none.
        logger: The process log of the run.
        context: The run's context.
    """

    front_end: FeatureFrontEnd
    """The frozen centre, scale and ``asinh`` of the features."""
    chart: AlphaChart
    """The chart of the model's output."""
    compile_targets: ClassVar[tuple[str, ...]] = ()
    """
    The names of the members that hold the network.

    Each member is a module, or a ``ModuleList`` that is compiled per element. The dict
    handling, the front end and the chart around them stay eager.
    """

    def __init__(
        self,
        model_config: ConfigT,
        lattice_config: LatticeConfig,
        lattice: Lattice | None = None,
        site: CheckpointSite = NO_CHECKPOINTS,
        *,
        logger: NeurdeProcessLog,
        context: NeurdeContext,
    ) -> None:
        super().__init__(
            model_config,
            lattice_config,
            lattice,
            logger=logger,
            context=context,
        )
        cfg = self.model_config
        self.checkpoints = ComponentCheckpoints(
            self,
            site=site,
            model_config=cfg,
            lattice_config=lattice_config,
            interface=component_interface(
                cfg, lattice_config, name="stabilizer", exempt=cfg.INTERFACE_EXEMPT
            ),
        )
        self.precision = PrecisionPolicy(physics=self.numeric.dtype)
        self.front_end = FeatureFrontEnd(
            self.input_feature_channels(), cfg.front_end, numeric=self.numeric
        )
        self.chart = AlphaChart(
            cfg.alpha_min,
            cfg.alpha_init,
            cfg.alpha_max,
            numeric=self.numeric,
            fit=cfg.front_end,
        )
        self.to(self.numeric.device)

    @property
    def chart_fitted(self) -> bool:
        """Whether the chart has been fitted to a teacher scale."""
        return bool(self.chart.fitted)

    def build_features(self, fields: Fields) -> torch.Tensor:
        """
        Build the learned input of *fields*, before the front end.

        Args:
            fields: The run's fields.

        Returns:
            The feature tensor, shape ``(batch, channels, *grid)``, in the precision of the
            carrier, on the run's device.
        """
        features = self.input_spec.build_features(
            fields,
            solver=self,
            parameters=self.physics_parameters,
            component="stabilizer",
        )
        return features.to(device=self.numeric.device)

    def observe(self, fields: Fields, teacher_scale: torch.Tensor | None) -> None:
        """
        Keep cells of one train batch for the fit of what is not yet fitted.

        The method keeps the features. It also keeps the scale of the teacher when the
        dataset has one.

        Args:
            fields: The fields of the train batch.
            teacher_scale: The scale of the teacher, or ``None`` when the dataset has none.
        """
        if not self.front_end.is_fitted:
            applied = self.normalize(fields)
            try:
                self.front_end.observe(self.build_features(fields))
            finally:
                self.denormalize(fields, applied)
        if teacher_scale is not None and not self.chart_fitted:
            self.chart.observe(teacher_scale)

    def fit(self) -> str:
        """
        Fix what the observed cells fit, and say what that was.

        The method leaves a front end or a chart that is already fitted as it is. A resumed
        or pretrained model has one. What is fitted travels with the state of the model and
        is frozen.

        Returns:
            A one-line description of the fit. It is empty when nothing was fitted.
        """
        parts: list[str] = []
        if self.front_end.reservoir is not None:
            fit = self.front_end.fit()
            scale = fit["scale"]
            parts.append(
                f"{scale.numel()} feature scales in "
                f"[{scale.min():.3g}, {scale.max():.3g}]"
            )
            if bool(fit["constant"].any()):
                parts.append(f"{int(fit['constant'].sum())} constant channel(s)")
            if bool(fit["fallback"].any()):
                parts.append(
                    f"{int(fit['fallback'].sum())} channel(s) on the quantile fallback"
                )
        if self.chart.reservoir is not None:
            parts.append(f"chart scale {self.chart.fit():.3g}")
        elif not self.chart_fitted:
            parts.append("no teacher scale in the data: chart scale left at 1")
        return ", ".join(parts)

    def input_feature_channels(self) -> int:
        """
        Count the channels of the concatenated input feature tensor.

        Returns:
            The number of channels.
        """
        return self.input_spec.feature_channels(
            ChannelDims(D=self.context.grid.D, Q=self.lattice.Q)
        )

    @property
    @override
    def needs_fit(self) -> bool:
        """Whether the front end or the chart has not been fitted to a train split."""
        return not (self.front_end.is_fitted and self.chart_fitted)

    @override
    def compile_core(self) -> CompileLayout:
        """
        Compile :attr:`compile_targets`.

        The method stashes each eager module as ``_<name>_eager`` beside its compiled one.
        Compiling again recompiles the eager one. The full ``forward`` stays eager.
        ``model.compile()`` on it traced the calculator glue and segfaulted ROCm
        Inductor under DDP.

        Returns:
            The layout of the compiled members, for the ``learned_stabilizer`` arm.
        """
        compiled: list[str] = []
        for name in self.compile_targets:
            target = getattr(self, name)
            if isinstance(target, nn.ModuleList):
                for index, module in enumerate(target):
                    eager = f"_{name}_{index}_eager"
                    if not hasattr(self, eager):
                        setattr(self, eager, module)
                    target[index] = torch.compile(getattr(self, eager))
                    compiled.append(f"{name}[{index}]")
            else:
                eager = f"_{name}_eager"
                if not hasattr(self, eager):
                    setattr(self, eager, target)
                setattr(self, name, torch.compile(getattr(self, eager)))
                compiled.append(name)
        return CompileLayout(arm="learned_stabilizer", compiled=compiled)

    @override
    def arm_network(self, policy: PrecisionPolicy) -> None:
        """
        Cast the network to the network dtype of the policy.

        The front end and the chart are the ends of the model on the physics side. They
        stay in the physics dtype.
        """
        self.to(dtype=policy.network)
        self.front_end.to(dtype=policy.physics)
        self.chart.to(dtype=policy.physics)

    @override
    def _stabilizer_step(self, fields: Fields) -> None:
        features = self.front_end(self.build_features(fields))
        mask = self.filter(fields)
        self.stabilize(fields, features=features, mask=mask)

    @override
    def stabilize(
        self,
        fields: Fields,
        *,
        features: torch.Tensor | None,
        mask: torch.Tensor,
    ) -> None:
        if features is None:
            raise ValueError(f"{type(self).__name__} is learned and needs its features")
        self.predict_scale(fields, features=features, mask=mask)

    def predict_scale(
        self,
        fields: Fields,
        *,
        features: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        """
        Write the stability scale on *fields* from *features*, where *mask* holds.

        Args:
            fields: The run's fields.
            features: The learned input, after the front end.
            mask: The cells where the model acts, from :meth:`filter`.

        Raises:
            NotImplementedError: Always. A subclass overrides the method.
        """
        raise NotImplementedError
