# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define ``SurrogateSolver``, a learned surrogate as a solver.

A surrogate advances by evaluating a network and not by taking a physical trial. It has
no velocity set, no physics and no collide/advect pair. It shares with the physical
families everything around the step: the accepted-step loop, the clock, recording,
walltime preemption and the heartbeat. :class:`~neurde.solver.base.BaseSolver` holds
that.

The file is separate from ``base/solver.py`` because a surrogate fills only the
``predict`` hook. The model files subclass it and register under their own names. See
``docs/kinetic-theory/solver-and-run.qmd``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, override

import torch

from neurde.calculators import Calculator
from neurde.calculators.stencil import LatticeStencil, SpatialDerivativeHost
from neurde.checkpoints.component import ComponentCheckpoints
from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.physics import PhysicsConfig
from neurde.config.components.solver import SolverConfig, SurrogateSolverConfig
from neurde.context.context import NeurdeContext
from neurde.context.precision import PrecisionPolicy
from neurde.fields import Fields, FieldValue
from neurde.fields.recording import RecordingPayload
from neurde.fields.variables.catalog import VariableCatalog
from neurde.fields.variables.core import CLOCK_UNRECORDED, horizon_variables
from neurde.fields.variables.lag import lag_label, unlagged
from neurde.fields.variables.scoped import component_variables, widened_for_bags
from neurde.io.rollout.geometry_metadata import (
    RecordingGeometry,
    assemble_recording_geometry,
)
from neurde.lattice import get_lattice
from neurde.normalization import SOLVER_UNITS
from neurde.physics_schemes.base.offsets import check_reference_offsets
from neurde.runtime.distributed.process import ProcessConfig
from neurde.simulation.clock import start_clock
from neurde.solver.base.compile_layout import CompileLayout
from neurde.solver.base.learned import LearnedComponent
from neurde.solver.base.solver import BaseSolver
from neurde.solver.registry import register_solver
from neurde.solver.surrogate.obstacles import FLUID_MASK, SurrogateObstacles
from neurde.solver.surrogate.rollout import SurrogateRollout
from neurde.utils.differences import Partials

if TYPE_CHECKING:
    from torch import Tensor, nn

    from neurde.config.components.runtime_control import RuntimeControlConfig
    from neurde.config.run_models import SolverRunConfig
    from neurde.logging import NeurdeProcessLog
    from neurde.obstacles.case_obstacles import CaseObstacles


@register_solver("surrogate")
class SurrogateSolver(LearnedComponent, BaseSolver, SpatialDerivativeHost):
    """
    The base of the learned solvers: one network call is one accepted step.

    A subclass supplies :meth:`predict`. This class settles everything else: what the
    step returns, how the clock advances, and which variables exist. A surrogate's
    dataset is its case, and the dataset says all three.

    The model config comes from :meth:`model_config_of`. This class reads ``block_size``
    (default 1), ``dists`` or ``input_dists``, ``observables`` or ``input_observables``,
    ``history`` (default 1) and ``output_variables`` from it. The physics and the lattice
    of the case bind the observables projection. The network was trained on the flow that the
    obstacles shaped. A model reads the geometry of the case only when its ``obstacles``
    names ``fluid_mask``. The solver then steps the obstacles
    (:class:`~neurde.solver.surrogate.obstacles.SurrogateObstacles`): it keeps the mask on
    the carrier, and the runtime control moves the obstacles that a track drives.

    Args:
        run_cfg: The composed run config.
        context: The finished context that the solver is built on.
        process_config: The process and rank settings.
        obstacles: The case's obstacles at step zero. The solver steps them when the model
            reads ``fluid_mask``.
        logger: The process log.
        site: The checkpoint site of the model. The default keeps no files.
        channel_dependent: Whether the running statistics hold one number per channel
            and not one scalar per variable.

    Raises:
        TypeError: If ``solver`` is not a :class:`SurrogateSolverConfig`.
        ValueError: If the model reads ``fluid_mask`` and the case has an obstacle that a
            continuum immersed boundary enforces.

    Attributes:
        rollout: The rollout class,
            :class:`~neurde.solver.surrogate.rollout.SurrogateRollout`.
        stencil: The lattice stencil of the grid, with every axis wrapping. ``None`` when
            there is no lattice, or when the lattice has no integer links (a
            finite-volume velocity set).
        model_config: The model config, as a dict.
        dist_labels: The population labels. The list is empty.
        output_variables: The derived variables that the model config asks for. ``None``
            when it asks for none.
        output_variable_calculator: The calculator of ``output_variables``. ``None``
            when it asks for none.
    """

    rollout: ClassVar[type] = SurrogateRollout
    stencil: LatticeStencil | None
    obstacles: SurrogateObstacles | None  # ty: ignore[incompatible-mutable-override]

    @override
    def partials(self, field: Tensor) -> Partials:
        """
        Return the lattice-stencil partials of a field.

        Args:
            field: The field, shape ``(B, D, *spatial)``.

        Returns:
            The partials as ``partial(i, j)``.

        Raises:
            ValueError: If the solver has no stencil. It has no velocity set, or its velocity
                set has no integer links.
        """
        if self.stencil is None:
            raise ValueError(
                f"{type(self).__name__} has no lattice stencil: it has no velocity set, "
                "or its velocity set has no integer links"
            )
        return self.stencil.partials(field)

    @override
    def host_runtime_control(
        self, runtime_control: RuntimeControlConfig | None
    ) -> RuntimeControlConfig | None:
        """
        Return the bindings that drive an obstacle, when the model reads the obstacles.

        A surrogate has no forcing law and no faces for a track to drive, and the
        drivers of a case, such as the ``drive:`` of a source, are not its input. The
        tracks that move or resize an obstacle change the mask that the model reads. The
        alarms and the signals watch a physical state that a surrogate does not keep.

        Args:
            runtime_control: The runtime control config of the run, or ``None`` for
                none.

        Returns:
            The config with the ``obstacles.`` and ``geometry.`` bindings only. ``None``
            when the model does not read the obstacles or the run drives none.
        """
        if self.obstacles is None or runtime_control is None:
            return None
        bindings = [
            binding
            for binding in runtime_control.bindings
            if binding.target.startswith(("obstacles.", "geometry."))
        ]
        if not bindings:
            return None
        return runtime_control.model_copy(
            update={
                "bindings": bindings,
                "alarm_regions": {},
                "alarms": {},
                "signals": [],
            }
        )

    @classmethod
    @override
    def class_for(cls, solver_config: SolverConfig) -> type[BaseSolver]:
        """
        Return the network that ``solver.model`` names.

        The case names the network by the ``type`` of its model block, and each network is
        a class of the model registry. A block of another family has the class of that
        family.

        Args:
            solver_config: The solver block of the case.

        Returns:
            The class of the network, or this class for a block that is not a
            :class:`SurrogateSolverConfig`.
        """
        if isinstance(solver_config, SurrogateSolverConfig):
            from neurde.solver.surrogate.registry import get_surrogate_model_class

            return get_surrogate_model_class(solver_config.model.type)
        return cls

    @classmethod
    def model_config_of(cls, run_cfg: SolverRunConfig) -> dict[str, Any]:
        """
        Return the model config of a run as a mapping.

        A family whose solver block is not a :class:`SurrogateSolverConfig` overrides it
        and states its own.

        Args:
            run_cfg: The composed run config.

        Returns:
            The model block of ``solver``, without the keys it leaves unset.

        Raises:
            TypeError: If ``solver`` is not a :class:`SurrogateSolverConfig`.
        """
        case = run_cfg.simulation
        if not isinstance(case.solver, SurrogateSolverConfig):
            raise TypeError(
                f"case {case.id!r} has solver.type={case.solver.type!r}, "
                "and SurrogateSolver builds from solver.type='surrogate'"
            )
        return case.solver.model.model_dump(exclude_none=True)

    def log_parameter_count(self, title: str, network: nn.Module) -> None:
        """
        Log the size of the network that this wrapper owns.

        ``log_built`` calls it.

        Args:
            title: The name of the network in the message.
            network: The network whose parameters are counted.
        """
        n_params = sum(p.numel() for p in network.parameters())
        self.logger.info(f"Number of parameters in {title}: {n_params}")

    def __init__(
        self,
        run_cfg: SolverRunConfig,
        *,
        context: NeurdeContext,
        process_config: ProcessConfig,
        obstacles: CaseObstacles,
        logger: NeurdeProcessLog,
        site: CheckpointSite = NO_CHECKPOINTS,
        channel_dependent: bool = False,
    ) -> None:
        super().__init__(
            run_cfg,
            context=context,
            process_config=process_config,
            obstacles=obstacles,
            logger=logger,
            site=site,
            channel_dependent=channel_dependent,
        )
        self.model_config = self.model_config_of(run_cfg)
        self.block_size = int(self.model_config.get("block_size", 1))
        self.obstacles = (
            SurrogateObstacles(obstacles, self)
            if FLUID_MASK in self.model_config.get("obstacles", ())
            else None
        )
        self.lattice = None
        self.stencil = None
        self.dist_labels: list[str] = []
        self._init_field_catalog()
        self._init_output_calculator()
        self.checkpoints = ComponentCheckpoints(
            self,
            site=site,
            model_config=self.model_config,
        )
        self.precision = PrecisionPolicy(physics=self.numeric.dtype)
        # A surrogate introduces no units of its own; its physics declares the
        # quantities the moments it extracts are measured in.
        self.declare_units()
        if self.obstacles is not None:
            self.obstacles.declare_units()
        self.bind_observable_physics(
            run_cfg.simulation.physics, run_cfg.simulation.lattice
        )

    def predict(self, fields: Fields) -> Fields:
        """
        Evaluate the network once on the carrier.

        The method mutates *fields* in place and returns it.

        Args:
            fields: The carrier of the step.

        Returns:
            The carrier with the prediction.

        Raises:
            NotImplementedError: Always. Each model implements it.
        """
        raise NotImplementedError

    @override
    def compile_core(self) -> CompileLayout:
        """
        Compile the step whole.

        The step is one network call, with no trial stages to split and no iterative
        equilibrium to keep eager. The compiled step shadows the method on the instance.
        The eager step is kept beside it, so compiling twice compiles the eager step
        again and not the compiled one.

        Returns:
            The layout of what the method compiled.
        """
        eager = self.__dict__.get("_step_eager", self.step)
        setattr(self, "_step_eager", eager)  # noqa: B010
        setattr(self, "step", torch.compile(eager))  # noqa: B010
        return CompileLayout(arm="full_step", compiled=["step"])

    @override
    def trial(self, fields: Fields) -> tuple[bool, Fields]:
        fields = self.predict(fields)
        self._finalize_step_observables(fields)
        return True, fields

    def bind_observable_physics(
        self,
        physics_config: PhysicsConfig,
        lattice_config: LatticeConfig,
    ) -> None:
        """
        Bind the lattice and the physics for the observables projection.

        The projection extracts the moments from ``F`` after the predict. Learned
        surrogates do not collide or stream. Eval and recording still need the observable
        projection of the teacher LBM, such as the density and the velocity. The method
        therefore builds the velocity set here, only when that projection is asked for.

        Args:
            physics_config: The physics block of the case.
            lattice_config: The lattice of the case.
        """
        from neurde.physics_schemes import get_physics

        ctx = self.context
        self.lattice = get_lattice(lattice_config, self.numeric, logger=self.logger)
        self.physics = get_physics(
            physics_config,
            lattice=self.lattice,
            context=ctx,
            solver_family="lbm",
            logger=self.logger,
        )
        check_reference_offsets(self.physics)
        self._refresh_stencil()

    def _refresh_stencil(self) -> None:
        """
        Rebuild the lattice stencil of the grid.

        The observable calculators take their derivatives with it. A finite-volume
        velocity set has no integer links, so it has no stencil, and a derivative
        calculator refuses the host.
        """
        lattice = self.lattice
        self.stencil = (
            None
            if lattice is None or lattice.links is None
            else LatticeStencil(
                self.context.layout, lattice, frozenset(range(lattice.D))
            )
        )

    def _finalize_step_observables(self, fields: Fields) -> None:
        """
        Bring the observables in line with what the network produced.

        The observables projection recomputes them from ``F``, so it applies only when the
        network predicts populations. A network that predicts observables end to end,
        such as an FNO, leaves ``F`` as it was handed in. Projecting that would
        overwrite the prediction with the moments of the input and cut it off from the
        loss.
        """
        physics = self.physics
        predicts_dists = bool(self.model_config.get("dists"))
        if (
            physics is not None
            and predicts_dists
            and physics.populations.mass_label in fields.dists
        ):
            physics.finalize_step_observables(fields)
        if self.output_variable_calculator is not None:
            self.output_variable_calculator.apply(fields, self, partition="observables")

    @override
    def refresh_spatial(self, *, moved: bool) -> None:
        super().refresh_spatial(moved=moved)
        if moved:
            self._refresh_stencil()

    def _init_field_catalog(self) -> None:
        dists = self.model_config.get("dists") or self.model_config.get("input_dists")
        self.field_catalog: VariableCatalog = component_variables(
            spatial_ndim=self.context.grid.D,
            dist_labels=self._with_window(dists or ()),
            observable_labels=self._observable_catalog_labels(),
        ).with_variables(*horizon_variables())

    def _with_window(self, names: Sequence[str]) -> tuple[str, ...]:
        """*names* and the earlier frames of each the model's input window carries."""
        history = int(self.model_config.get("history") or 1)
        return (
            *names,
            *(lag_label(name, lag) for name in names for lag in range(1, history)),
        )

    def _observable_catalog_labels(self) -> tuple[str, ...]:
        observables = self.model_config.get("observables") or self.model_config.get(
            "input_observables"
        )
        if isinstance(observables, str):
            observables = [] if observables == "all" else [observables]
        labels: list[str] = list(self._with_window(observables or ()))
        for name in self.model_config.get("output_variables") or []:
            if isinstance(name, str):
                labels.append(name)
        labels.extend(self.context.core_observables)
        return tuple(dict.fromkeys(labels))

    def _init_output_calculator(self) -> None:
        requested = self.model_config.get("output_variables")
        if requested is None:
            self.output_variables = None
            self.output_variable_calculator = None
            return
        self.output_variables = requested
        self.output_variable_calculator = Calculator(requested)
        self.context.declare(
            self.output_variable_calculator.variables(
                self.context.grid.D, self.context.units
            ),
            self.output_variable_calculator.unit_dimensions(),
        )

    @override
    def make_fields(
        self,
        *,
        dists: Mapping[str, FieldValue] | None = None,
        mesoscopic: Mapping[str, FieldValue] | None = None,
        observables: Mapping[str, FieldValue] | None = None,
        obstacles: Mapping[str, FieldValue] | None = None,
        units: str | None = None,
    ) -> Fields:
        """
        Build a catalog-backed carrier for this model.

        The dataset is the case of the model, so a bag can hold variables beyond the
        channels that the model consumes. A loader that asked for ``all`` observables
        does that. So does a file that recorded populations the model does not read. The
        catalog registers those variables and does not refuse them. That separates the
        carrier of a surrogate from a simulate initial condition.

        Args:
            dists: The populations, by name. ``None`` means none.
            mesoscopic: The mesoscopic fields, by name. ``None`` means none.
            observables: The observables, by name. ``None`` means none.
            obstacles: The obstacle fields, by name. ``None`` or an empty mapping gives
                a model that reads ``fluid_mask`` the mask of the case at step zero, and
                any other model none.
            units: The name of the unit system that tags the carrier. ``None`` uses the
                solver units.

        Returns:
            The carrier.

        Raises:
            RuntimeError: If the variables are not sealed yet.
        """
        if not self.context.variables.sealed:
            raise RuntimeError(
                "the variables are not sealed: bind every model before creating a "
                "carrier"
            )
        self.field_catalog = widened_for_bags(
            self.field_catalog,
            dists=dists,
            mesoscopic=mesoscopic,
            observables=observables,
            spatial_ndim=self.context.grid.D,
        ).with_variables(
            *(
                spec
                for spec in self.context.variables.catalog.specs.values()
                if spec.partition == "obstacles"
            )
        )
        if not obstacles and self.obstacles is not None:
            obstacles = {FLUID_MASK: self.obstacles.fluid()}
        return Fields.build(
            catalog=self.field_catalog,
            dists=dists,
            mesoscopic=mesoscopic,
            observables=observables,
            obstacles=obstacles,
            units=units if units is not None else SOLVER_UNITS,
            normalization_type="none",
        )

    def ensure_rollout_time_observables(self, fields: Fields) -> None:
        """
        Start the clock at rollout entry, stepping by the time step of the model.

        The model needs a fixed time step.

        Args:
            fields: The carrier of the rollout.

        Raises:
            ValueError: If the temporal axis has no fixed time step.
        """
        time = self.context.time
        if time.dt is None:
            raise ValueError(
                f"the temporal axis is {time.type!r} and has no fixed step; a "
                "surrogate clock needs a fixed dt"
            )
        dt = time.dt
        start_clock(
            fields.observables,
            index=self._resolve_rollout_t0_index(fields.observables, dt=dt),
            dt=dt,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
        )

    @override
    def recording_geometry(self) -> RecordingGeometry:
        """
        Return the cells that the obstacles cover, for the rollout file to record.

        Returns:
            The recording geometry. Nothing is solid when the model does not read the
            obstacles.
        """
        walls = None if self.obstacles is None else self.obstacles.walls
        return assemble_recording_geometry(
            self.context.layout.local_grid,
            numeric=self.numeric,
            solid=None if walls is None else walls.solid,
        )

    @override
    def recording_payload(
        self, fields: Fields, *, forecast: bool = False
    ) -> RecordingPayload:
        """
        Take the snapshot of one step: its predicted observables and populations.

        The snapshot has every observable except the step of the clock, which is a
        property of the run and not of a step. It also leaves out the lagged copies of
        the input window.

        Args:
            fields: The carrier after the step.
            forecast: Unused. A surrogate keeps the same variables in a file and in the
                forecast.

        Returns:
            The snapshot of the step.
        """
        del forecast
        return RecordingPayload(
            observables={
                name: value
                for name, value in fields.observables.items()
                if name not in CLOCK_UNRECORDED and unlagged(name) == name
            },
            mesoscopic={
                "dists": {
                    name: value
                    for name, value in fields.dists.items()
                    if unlagged(name) == name
                }
            },
        )


__all__ = ["SurrogateSolver"]
