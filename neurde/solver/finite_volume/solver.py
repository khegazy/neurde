# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The finite-volume solver: the step hooks and the concrete class.

The file holds :class:`FiniteVolumeSolver`. Its step is a script, and the physics are its members.
The half of the step that is not physics is
:class:`~neurde.solver.finite_volume.timestepping.policy.FiniteVolumeTimeStepping`, read as
``self.step_policy``. It takes the backup, chooses the CFL time step and decides whether
the candidate becomes an accepted step.

It is a separate file because the solver registry names the class ``finite_volume``, and
``neurde.solver.plugins`` imports this module to register it. The members are in the sibling
packages (``collision``, ``transport``, ``timestepping``, ``forcing``). This file only calls
them in order. The rollout and the IO are in :mod:`neurde.solver.finite_volume.rollout`.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal, override

import torch

from neurde.calculators.stencil import SpatialDerivativeHost
from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.common.boundary_conditions import BoundaryConditions
from neurde.config.components.closure_base import ClosureConfig
from neurde.config.components.solver import FiniteVolumeSolverConfig
from neurde.config.components.subgrid import (
    BruggemanEffectiveViscosity,
    EffectiveViscosityConfig,
)
from neurde.config.finite_volume_policy_models import (
    DugksTransportConfig,
    SemiLagrangianTransportConfig,
)
from neurde.context.context import NeurdeContext
from neurde.equilibrium_closures.numeric.grad import GradEquilibrium
from neurde.fields import Fields
from neurde.fields.recording import RecordPolicy
from neurde.fields.variables.names import (
    thermal_time_variable,
    viscous_time_variable,
)
from neurde.fields.variables.spec import VariableSpec, mesoscopic
from neurde.forcing.variables import (
    forcing_variables,
)
from neurde.grid.patch import Patch
from neurde.ibm.blanked import apply_blanked_populations_from_equilibrium
from neurde.ibm.recording import immersed_geometry
from neurde.io.rollout.geometry_metadata import assemble_recording_geometry
from neurde.kinetic.contracts import GradPopulationContract
from neurde.kinetic.gauge import FixedGauge
from neurde.kinetic.populations import FiniteVolumePopulationModel, SolverFamily
from neurde.lattice import (
    Lattice,
    get_lattice,
    require_lattice,
)
from neurde.obstacles.pose import ObstaclePose
from neurde.physics_schemes.base.moment_source import MomentSource
from neurde.porous.physics import PorousPhysics
from neurde.porous.viscosity import PorousViscosity
from neurde.runtime.distributed.process import ProcessConfig
from neurde.simulation.clock import clock_in_case_units
from neurde.simulation.metrics import format_metric_value
from neurde.solver.base import KineticSolver
from neurde.solver.base.compile_layout import CompileLayout
from neurde.solver.base.errors import IterationRefusedError
from neurde.solver.base.refinement.fine_run import refined_run
from neurde.solver.finite_volume.amr.hierarchy import FiniteVolumeHierarchy
from neurde.solver.finite_volume.boundaries.display import face_overlays
from neurde.solver.finite_volume.boundaries.ghost_states import (
    SolverScales,
    in_solver_units,
)
from neurde.solver.finite_volume.boundaries.state import BoundaryState
from neurde.solver.finite_volume.collision.collision import (
    FiniteVolumeCollision,
    Vacuum,
)
from neurde.solver.finite_volume.diagnostics import StabilizerDiagnostics
from neurde.solver.finite_volume.diagnostics.step_metrics import StepMetrics
from neurde.solver.finite_volume.forcing.staged import StagedForce
from neurde.solver.finite_volume.obstacles import FiniteVolumeObstacles
from neurde.solver.finite_volume.physics.base import FiniteVolumePhysics
from neurde.solver.finite_volume.populations.frames import FixedFrameMap
from neurde.solver.finite_volume.populations.kinetics import (
    ForceShift,
    Kinetics,
)
from neurde.solver.finite_volume.populations.population_map import PopulationLatticeMap
from neurde.solver.finite_volume.reconstruction import build_reconstruction
from neurde.solver.finite_volume.run_validation import (
    AbortControls,
    validate_finite_volume_prandtl,
)
from neurde.solver.finite_volume.step.step_scratch import StepScratch
from neurde.solver.finite_volume.step.work import FiniteVolumeStepWork
from neurde.solver.finite_volume.subgrid.added import finite_volume_viscosity
from neurde.solver.finite_volume.timescheme import (
    StageScheme,
    TimeScheme,
    TrapezoidScheme,
)
from neurde.solver.finite_volume.timestepping.policy import FiniteVolumeTimeStepping
from neurde.solver.finite_volume.transport import (
    DugksTransport,
    SemiLagrangianTransport,
    StepContext,
    Transport,
)
from neurde.solver.finite_volume.transport.dugks.face_pass import FacePass
from neurde.solver.finite_volume.transport.realizability import RealizabilityLimiter
from neurde.solver.registry import register_solver
from neurde.utils.compile import compile_scope
from neurde.utils.differences import Partials, central_partials, gradient
from neurde.utils.layout import SPATIAL_AXIS_NAMES
from neurde.utils.limiters import build_limiter
from neurde.utils.nvtx import nvtx_range

from .rollout import FiniteVolumeRollout

if TYPE_CHECKING:
    from neurde.config.components.forcing import ForceCentering
    from neurde.config.components.refinement import PatchConfig
    from neurde.config.run_models import SolverRunConfig
    from neurde.fields.carrier import PartitionView
    from neurde.io.gather.recorder import ResultRecorder
    from neurde.io.rollout.geometry_metadata import RecordingGeometry
    from neurde.logging import NeurdeProcessLog
    from neurde.obstacles.case_obstacles import CaseObstacles
    from neurde.simulation.protocols import StatisticsOwner
    from neurde.solver.base import BaseSolver
    from neurde.solver.base.protocols import ComponentState
    from neurde.solver.finite_volume.diagnostics.observer import StepObserver
    from neurde.solver.finite_volume.forcing.applicator import (
        FiniteVolumeForceApplicator,
    )
    from neurde.solver.finite_volume.timestepping.backup import TrialBackup
    from neurde.solver.finite_volume.transport.face_map import FaceMap
    from neurde.units.validation import CheckResult

Tensor = torch.Tensor


MOMENT_PASSES = 12
"""
The most passes of :meth:`FiniteVolumeSolver.matched_moments`.

Two passes reach round-off for a gas with a density ratio of eight. A ratio of a
thousand and a pressure ratio of 1e5 take eleven.
"""

MOMENT_REFERENCE = 1e-9
"""
The miss, relative to the size of an observable, that the equilibrium of a start may have
against that observable for :meth:`FiniteVolumeSolver.matched_moments` to match it.

The equilibrium gives back every observable of the closure to round-off. An observable
that it does not give back is not a moment of the populations, and the method leaves it
alone.
"""

MOMENT_LIMIT = 1e-6
"""
The miss, relative to the size of the observables, above which
:meth:`FiniteVolumeSolver.matched_moments` refuses its populations.

Two passes in twelve end above round-off but below it for a hard state, and the books of
a run keep that miss. A blast between two walls at a pressure ratio of 1e5 ends at 4e-5
after forty passes, because a cold cell holds more non-equilibrium energy than its
observables can take.
"""


@register_solver("finite_volume")
class FiniteVolumeSolver(KineticSolver, SpatialDerivativeHost):
    """
    The finite-volume solver: the step script over its members.

    The registry holds it as ``SOLVER_REGISTRY["finite_volume"]``. :meth:`FiniteVolumeSolver.from_run`
    builds it from a run, for the host that drives it.

    The class maps the decomposed candidate of [@Kallikounis2022, Sec. III B 4] onto
    :class:`~neurde.fields.Fields`. The members do the physics. This class calls them in order.

    **The step**, in call order (``trial``). The member that a phase lives on follows the
    arrow::

        step_policy.begin_trial                        -> FiniteVolumeTimeStepping: backup, trial dt
        force_applicator.stage                   -> FiniteVolumeForceApplicator: sources of t^n
        collide                                  -> time_scheme: FiniteVolumeCollision, collided, bar-plus
        advect                                   -> time_scheme: transport, the populations that arrive
            (face flux transport, once per axis:   in each cell, in the old frame
              face pass -> FacePass, divergence)
        finalize_step_observables:                    -> transport: the populations of t^{n+1} and
            (face flux transport: the              the observables in the new frame
              reframe -> FrameMap)
        compute_equilibrium_populations        -> Kinetics: feq / geq of t^{n+1}
        continuum IBM fills, then the            -> FiniteVolumeContinuumIBMManager
          equilibrium refresh they ask for       -> Kinetics
        trapezoid force corrector (collide and   -> the same phases, on the average of
          advect again, only when staged)           the sources at t^n and t^{n+1}
        step_policy.judge                              -> FiniteVolumeTimeStepping: accept or restore

    The step runs under ``single_step_collide_advect`` (collide and advect) and
    ``_single_step_post_advect`` (finalize, equilibria, IBM, corrector). The domain boundary
    specs live on ``self.boundary``, and the transport reads them on each call. The
    bookkeeping of the trial lives on the step work (``work.scratch``).

    **Members**: ``kinetics`` (:class:`~neurde.solver.finite_volume.populations.kinetics.Kinetics`),
    ``frames`` (:class:`~neurde.solver.finite_volume.populations.frames.FrameMap`), ``collision``
    (:class:`~neurde.solver.finite_volume.collision.collision.FiniteVolumeCollision`), ``transport``
    (:class:`~neurde.solver.finite_volume.transport.dugks.transport.DugksTransport`, which holds the
    face pass), ``time_scheme``
    (:class:`~neurde.solver.finite_volume.timescheme.trapezoid.TrapezoidScheme`, which pairs the collision
    with the transport), ``step_policy``
    (:class:`~neurde.solver.finite_volume.timestepping.policy.FiniteVolumeTimeStepping`), ``force_applicator``,
    ``obstacles`` (the link walls and the continuum-IBM obstacles) and ``metrics``
    (:class:`~neurde.solver.finite_volume.diagnostics.step_metrics.StepMetrics`).

    **Telemetry.** The class holds the per-step reporting protocol of the host
    (:meth:`record_step`, :meth:`on_rollout_finished`, :meth:`rollout_snapshot_suffix`,
    :meth:`rollout_record_step_metrics`). It assembles the reports from ``self.metrics``.

    The rollout and the IO are in :class:`~neurde.solver.finite_volume.rollout.FiniteVolumeRollout`.

    **Observing a step.** Set ``observer`` to a
    :class:`~neurde.solver.finite_volume.diagnostics.observer.StepObserver` to read the phases of every
    trial. The hooks run in the host-level step script, outside the compiled regions, and in
    this order::

        after_collide(fields, scratch)
        after_face_pass(fields, axis, result)    once per spatial axis
        after_reframe(fields)
        on_trial(fields, accepted, dt, failure)  accepted, or refused and restored

    With no observer, which is the default, the step takes one ``is not None`` test per hook.

    The solver takes the transport, the CFL number and the abort controls from
    ``case.solver``, and the equilibria of the run from the case and the model.

    Args:
        run_cfg: The composed run config.
        context: The run's context.
        process_config: The process and device configuration of the run.
        obstacles: The obstacles of the case.
        logger: The process logger.
        site: The checkpoint site of a training run. The solver has no learned part and
            ignores it.

    Raises:
        TypeError: If ``case.solver`` is not a :class:`FiniteVolumeSolverConfig`.
        ValueError: If a semi-Lagrangian run has continuum IBM obstacles.
    """

    step_policy: FiniteVolumeTimeStepping  # ty: ignore[incompatible-mutable-override]
    transport: Transport
    time_scheme: TimeScheme
    metrics: StepMetrics
    obstacles: FiniteVolumeObstacles  # ty: ignore[incompatible-mutable-override]
    physics: FiniteVolumePhysics[Any]  # ty: ignore[incompatible-mutable-override]
    force_applicator: FiniteVolumeForceApplicator
    observer: StepObserver | None = None
    force_centering: ForceCentering
    force_corrector_backup: TrialBackup | None
    periodic: tuple[bool, ...]
    """
    Whether each axis wraps.

    These are the periodic axes of the case. The faces that the initial state stages
    (:attr:`boundary`) agree with them.
    """
    SOLVER_DIMENSIONLESS: ClassVar[tuple[str, ...]] = ("cfl", "added_time")
    """
    The step bookkeeping that this solver introduces. No unit system converts it.

    A CFL number is a ratio in every frame. The viscous time that the closures add
    (``added_time``) is a time in the solver's own units. The solver holds the same numbers
    in whatever units the case uses and never records them. The viscous time of each
    population is not here. It is recorded, in the units of the case, as
    ``viscous_time_<label>``.

    The step itself is not here. The ``dt`` is the run's clock. The core table declares it
    once as an observable that carries time, and a solver reads it and does not introduce
    one. The populations are the physics' (:meth:`population_variables`).
    """
    solver_family: ClassVar[SolverFamily] = "finite_volume"
    takes_population_corrector: ClassVar[bool] = False
    rollout: ClassVar[type] = FiniteVolumeRollout
    supports_domain_decomposition: ClassVar[bool] = False

    # -------------------------------------------------------------------------------- #
    #                                   CONSTRUCTION                                   #
    # -------------------------------------------------------------------------------- #

    @classmethod
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """
        Declare the state that a finite-volume run introduces besides its populations.

        The step bookkeeping is not converted. A CFL number is a ratio in every frame. The
        added time is a time in the solver's own units, which the solver never records. The
        declaration is therefore dimensionless and carries no label. The function does not
        declare ``dt``. The clock belongs to the core table, in observables, where it
        carries time. The state sections are this solver's alone, because a finite-volume
        trial stages its faces and scratches on each step.

        Args:
            D: The number of spatial dimensions. The declaration does not depend on it.

        Returns:
            The variable specs.
        """
        return tuple(
            mesoscopic(name, owner=cls.__name__) for name in cls.SOLVER_DIMENSIONLESS
        )

    def __init__(
        self,
        run_cfg: SolverRunConfig,
        *,
        context: NeurdeContext,
        process_config: ProcessConfig,
        obstacles: CaseObstacles,
        logger: NeurdeProcessLog,
        site: CheckpointSite = NO_CHECKPOINTS,
    ) -> None:
        case = run_cfg.case
        config = case.solver
        if not isinstance(config, FiniteVolumeSolverConfig):
            raise TypeError(
                f"case {case.id!r} has solver.type={config.type!r}, "
                "and FiniteVolumeSolver builds from solver.type='finite_volume'"
            )
        periodic_axes = case.boundary_conditions.periodic_axes
        self.boundary = BoundaryState()
        self.periodic = tuple(axis in periodic_axes for axis in range(context.grid.D))
        self._case_boundary: BoundaryState | None = None
        self.forcing_term = None
        self.force_centering = "explicit"
        self.implicit_forcing = False
        self.force_corrector_backup = None
        self.config = config
        super().__init__(
            run_cfg,
            context=context,
            process_config=process_config,
            obstacles=obstacles,
            logger=logger,
            site=site,
        )
        self.obstacles = FiniteVolumeObstacles(obstacles, self)
        self.kinetics = self.setup_kinetics(run_cfg.equilibrium_closures)
        self.setup_finite_volume_solver(config=self.config)
        self.obstacles.build_immersed()
        # The forcing reads the obstacles just attached (a thermal obstacle picks the Hermite
        # application), so it is built after them.
        from neurde.solver.finite_volume.forcing.policy import attach_forcing

        attach_forcing(self, case.physics)
        self.porous_viscosity = self.setup_porous_viscosity(case.subgrid.effective)
        self.collision = FiniteVolumeCollision(
            self.numeric,
            self.kinetics,
            vacuum=(
                None
                if config.vacuum_density is None
                else Vacuum(config.vacuum_density, context.grid.dx)
            ),
            viscosity=finite_volume_viscosity(
                self.numeric,
                self.kinetics,
                context.grid.spacings,
                periodic_axes=periodic_axes,
                eddy=case.subgrid.eddy,
                shock=case.subgrid.shock,
                medium=self.porous_viscosity,
                lattice_dimension=self.lattice.D,
            ),
        )
        realizability = self.physics.realizability()
        cells_swept = (
            math.ceil(config.cfl)
            if isinstance(config.transport, SemiLagrangianTransportConfig)
            else 1
        )
        limiter = (
            None
            if realizability is None
            else RealizabilityLimiter(
                self.kinetics,
                realizability,
                dim=context.grid.D,
                cells_swept=cells_swept,
            )
        )
        self.limiter = limiter
        match config.transport:
            case SemiLagrangianTransportConfig() as semi_lagrangian:
                if obstacles.continuum_ibm:
                    raise ValueError(
                        "a semi-Lagrangian run has no continuum IBM obstacles: their "
                        "correctors are the face-flux scheme's"
                    )
                self.transport = SemiLagrangianTransport(
                    semi_lagrangian,
                    context=context,
                    frames=self.frames,
                    kinetics=self.kinetics,
                    limiter=limiter,
                    cells_swept=cells_swept,
                )
            case DugksTransportConfig() as dugks:
                self.transport = DugksTransport(
                    FacePass(
                        self.numeric,
                        self.kinetics,
                        self.frames,
                        self.collision,
                        context,
                        build_reconstruction(dugks.reconstruction.scheme),
                        build_limiter(dugks.reconstruction.limiter),
                        dugks,
                        work=self.work,
                        force_centering=self.force_centering,
                    ),
                    context,
                    self.frames,
                    self.kinetics,
                    limiter=limiter,
                )
        if (walls := self.obstacles.build_walls()) is not None:
            match self.transport:
                case DugksTransport() as face_flux:
                    face_flux.face_pass.walls = walls
                case SemiLagrangianTransport() as read:
                    walls.refuse_for_semi_lagrangian()
                    if read.flux_read.cells_swept > 1:
                        raise ValueError(
                            f"the step sweeps up to {read.flux_read.cells_swept} cells: a node "
                            "may cross a wall, which the flux read does not handle"
                        )
                    read.walls = walls
        self.time_scheme = (
            TrapezoidScheme()
            if config.time_scheme is None
            else StageScheme(config.time_scheme, self)
        )
        abort = AbortControls.for_dtype(self.numeric.dtype, config)
        # The finite-volume family rejects trials, so it replaces the default
        # accept-every policy.
        self.step_policy = FiniteVolumeTimeStepping(
            self.numeric,
            self.kinetics,
            context,
            cfl=config.cfl,
            cfl_min=abort.cfl_min,
            min_dt=abort.min_dt,
            stall_cfl_ratio=abort.stall_cfl_ratio,
            stall_steps=abort.stall_steps,
            work=self.work,
            diagnostics=self.diagnostics,
            dist_labels=self.dist_labels,
            logger=self.logger,
            blanked_solid=self.blanked_solid_mask,
        )
        self.metrics = StepMetrics(
            diagnostics=self.diagnostics, step_policy=self.step_policy
        )

    @classmethod
    def population_variables(
        cls, model: FiniteVolumePopulationModel, D: int
    ) -> tuple[VariableSpec, ...]:
        """
        Declare the populations of the physics and their equilibria.

        They are populations and not scratch, so the live catalog puts them in ``dists``.
        None of them carries a unit. They are declared dimensionless and not converted
        (docs/notes/decisions/dugks_finite_volume_population_units.md).

        Args:
            model: The population model of the physics.
            D: The number of spatial dimensions.

        Returns:
            One variable spec for each population and each equilibrium.
        """
        return tuple(
            VariableSpec(name, "dists", record=False, owner=cls.__name__)
            for declared in model.populations
            for name in (declared.label, declared.equilibrium)
        )

    @classmethod
    @override
    def default_record_policy(cls, context: NeurdeContext) -> RecordPolicy:
        """
        Record the observables of the physics, the clock and the mesoscopic partition.

        The clock includes ``time_convection`` where the physics has a convective
        reference. The mesoscopic partition holds the populations and what the step carries.

        Args:
            context: The run's context. It names the core observables.

        Returns:
            The record policy.
        """
        return RecordPolicy.resolve(
            observables=[
                *context.core_observables,
                "time",
                "time_convection",
                "time_index",
            ],
            mesoscopic=["all"],
        )

    # -------------------------------------------------------------------------------- #
    #                                     THE STEP                                     #
    # -------------------------------------------------------------------------------- #

    @override
    def trial(self, fields: Fields) -> tuple[bool, Fields]:
        """
        Run the shared trial, with what only this solver can do at its boundary.

        Before the trial the method takes the telemetry baselines. After it the force
        applicator learns the accepted step. A refused trial gives a stateful forcing law
        the carry that it started from. The retry is the same step, and the law keys its
        next draw by the step that it advances from. The observer is told how the trial
        ended, with the failed cell when the trial was refused.

        Args:
            fields: The carrier at the start of the step.

        Returns:
            Whether the trial was accepted, and the carrier after it.
        """
        law = self.forcing_term
        carry = None if law is None else law.carry
        accepted, fields = super().trial(fields)
        if accepted:
            self.force_applicator.offset_dt = self.step_policy.trial_dt
            self.force_applicator.unoffset = False
        elif law is not None:
            law.carry = carry
        if self.observer is not None:
            self.observer.on_trial(
                fields,
                accepted,
                self.step_policy.trial_dt,
                None if accepted else self.diagnostics.last_step_failure,
            )
        return accepted, fields

    @override
    @torch.compiler.disable
    def single_step_collide_advect(self, fields: Fields) -> Fields:
        """Collide and advect, after the force applicator stages ``S^n``."""
        with nvtx_range("force_stage"):
            self.force_applicator.stage(fields)
        return super().single_step_collide_advect(fields)

    @override
    def collide(self, fields: Fields) -> Fields:
        """Collide the populations of the step, as the time scheme does."""
        return self.time_scheme.collide(self, fields)

    def staged_collide(
        self,
        fields: Fields,
        equilibria: Mapping[str, Tensor],
        dt: Tensor,
        sf: Tensor | None,
        sg: Tensor | None,
        zeroth: Mapping[str, Tensor] | None = None,
        added: Tensor | None = None,
        offset: Tensor | None = None,
    ) -> tuple[dict[str, Tensor], Mapping[str, Tensor]]:
        """
        Run the compiled region of the collide.

        The region is the collision, then the transport's prepare.

        It is a function of tensors and of this object, which stays put. The caller hands in
        the equilibria. The caller also hands in the staged sources ``sf`` and ``sg``, the rates of the
        zeroth moments that the physics carries (*zeroth*), and the time that the closures
        add (*added*), when the staging has read it at this state.

        Args:
            fields: The cell carrier.
            equilibria: The equilibrium of each population by label.
            dt: The step, in solver units.
            sf: The staged source of the ``f`` populations. ``None`` when there is none.
            sg: The staged source of the ``g`` populations. ``None`` when there is none.
            zeroth: The rates of the zeroth moments by name. ``None`` has none.
            added: The viscous time that the closures add. ``None`` reads it again.
            offset: The step that the stored populations are offset by, when it differs
                from *dt*. ``None`` takes it to be *dt*.

        Returns:
            The collided populations and what the transport prepared from them, by label.
        """
        collided = self.collision.collide_populations(
            fields, equilibria, dt, sf, sg, zeroth, added, offset
        )
        return collided.populations, self.transport.prepare(
            fields, equilibria, collided, dt
        )

    def step_context(self) -> StepContext:
        """
        Collect what the transport reads of the step in flight.

        Returns:
            The step context.
        """
        return StepContext(
            dt=self.work.require_dt(),
            trial_dt=self.step_policy.trial_dt,
            force=self.staged_force(),
            force_shift=self.staged_force_shift(at="cell"),
            boundary=self.boundary,
            observer=self.observer,
            compile_active=self.compile_active,
        )

    @override
    def advect(self, fields: Fields) -> Fields:
        """Advect the populations of the step, as the time scheme does."""
        return self.time_scheme.advect(self, fields)

    def finalize_step_observables(self, fields: Fields) -> None:
        """
        Finalize the observables after the advect.

        The transport recovers the observables from the advected populations
        [@Kallikounis2022, Sec. II C and Eqs. 6-8], and the solver writes the pressure. The
        tilde populations of ``t^{n+1}`` remain in ``fields.dists``.

        The method requires the advected scratch and the old frame from the collide and the
        advect. It replaces ``fields.dists`` (``ft`` and ``gt``). It writes density,
        velocity, temperature and pressure onto ``fields.observables``.

        Args:
            fields: The cell carrier, updated in place.

        Raises:
            RuntimeError: If the collide and the advect did not stage the advected
                populations and the old frame, or the work holds no ``StepScratch``.
        """
        if not self.post_advect_observables_ready(fields):
            raise RuntimeError(
                "finite-volume observables finalize requires advected scratch "
                "(collide → advect must run first)"
            )
        scratch = self.work.scratch
        if not isinstance(scratch, StepScratch):
            raise RuntimeError(
                "finite-volume observables finalize requires StepScratch"
            )
        advected = scratch.take_advected()
        old_velocity = scratch.old_velocity
        old_temperature = scratch.old_temperature
        if old_velocity is None or old_temperature is None:
            raise RuntimeError(
                "observables finalize needs the old frame collide stashed"
            )
        scratch.old_velocity = None
        scratch.old_temperature = None
        self.transport.finalize(
            fields, advected, old_velocity, old_temperature, self.step_context()
        )
        self.work.cleanup_scratch_if_empty()
        self.kinetics.pressure(fields.observables)
        like = fields.observables[self.kinetics.populations.mass_observable]
        for face_map in self.face_maps().values():
            face_map.publish(fields, like=like)
        if self.observer is not None:
            self.observer.after_reframe(fields)

    def post_advect_observables_ready(self, fields: Fields) -> bool:
        """
        Tell whether the collide and the advect staged the advected populations.

        They must also have staged the old frame.

        Args:
            fields: The cell carrier. Unused.

        Returns:
            ``True`` when both are staged.
        """
        scratch = self.work.scratch
        if not isinstance(scratch, StepScratch):
            return False
        return (
            scratch.has_advected
            and scratch.old_velocity is not None
            and scratch.old_temperature is not None
        )

    @override
    @torch.compiler.disable
    def _single_step_post_advect(self, fields: Fields) -> Fields:
        """Finalize the observables, equilibria and fills, then run a corrector."""
        fields = super()._single_step_post_advect(fields)
        with nvtx_range("ibm_fills"):
            fields = self._continuum_ibm_after_advect(fields)
            fields = self._walls_after_advect(fields)
        scratch = self.work.scratch
        if isinstance(scratch, StepScratch) and scratch.force_corrector_pending:
            with nvtx_range("force_corrector"):
                fields = self._run_force_trapezoid_corrector(fields)
        return fields

    def _continuum_ibm_after_advect(self, fields: Fields) -> Fields:
        """Apply the IBM post-advect fills and refresh the invalid equilibria."""
        manager = self.obstacles.immersed
        if manager is None:
            return fields
        thermodynamics = (
            self.kinetics.thermodynamics
            if self.physics.populations.has_gas_energy
            else None
        )
        re_eq = False
        blanked = False
        if manager.apply_blanked_post_advect(self, fields, thermodynamics):
            re_eq = True
            blanked = True
        if thermodynamics is not None and manager.apply_hybrid_thermal_observables(
            fields, physics=thermodynamics
        ):
            re_eq = True
        if re_eq:
            fields = self.compute_equilibrium_populations(fields)
        if blanked:
            # feq/geq refresh alone leaves Grad-negative ft/gt in the solid.
            manager.overwrite_blanked_populations(fields, self.physics.populations)
        return fields

    def _run_force_trapezoid_corrector(self, fields: Fields) -> Fields:
        """Collide and advect again with ``(S^n+S^{n+1})/2`` after the predictor."""
        from neurde.solver.finite_volume.forcing.staging import (
            finish_trapezoid_corrector,
        )

        finish_trapezoid_corrector(self, fields)
        fields = super().single_step_collide_advect(fields)
        fields = self._single_step_domain_faces(fields)
        fields = self._single_step_post_stream(fields)
        fields = super()._single_step_post_advect(fields)
        fields = self._continuum_ibm_after_advect(fields)
        return self._walls_after_advect(fields)

    def _walls_after_advect(self, fields: Fields) -> Fields:
        """Reset the wall obstacle cells to rest, with their equilibria."""
        walls = self.obstacles.walls
        if walls is None:
            return fields
        for name, value in walls.rest(fields.observables).items():
            fields.observables[name] = value
        self.kinetics.pressure(fields.observables)
        fields = self.compute_equilibrium_populations(fields)
        apply_blanked_populations_from_equilibrium(
            fields, populations=self.physics.populations, solid_mask=walls.solid
        )
        return fields

    def _single_step_physics_enter(self) -> None:
        use_compile = self.compile_active
        self._physics_compile_cm = compile_scope(use_compile)
        self._physics_compile_cm.__enter__()

    def _single_step_physics_exit(self) -> None:
        cm = self._physics_compile_cm
        if cm is not None:
            cm.__exit__(None, None, None)
            self._physics_compile_cm = None

    def _single_step_comm(
        self, dists: PartitionView, mesoscopic: PartitionView
    ) -> tuple[PartitionView, PartitionView]:
        """Skip the halo exchange, because a single-rank run has none."""
        return dists, mesoscopic

    def compute_equilibrium_populations(self, fields: Fields) -> Fields:
        """
        Compute the equilibria of the observables after the advect.

        The IO and the continuum IBM read them from ``fields.dists``.

        Args:
            fields: The carrier, updated in place.

        Returns:
            The same carrier.
        """
        equilibria = self.kinetics.equilibrium_populations(fields.observables)
        for population in self.physics.populations.populations:
            fields.dists[population.equilibrium] = equilibria[population.label]
        return fields

    @override
    def compile_core(self) -> CompileLayout:
        """
        Return the layout that compiles the cached transform kernels.

        :meth:`_single_step_physics_enter` scopes the kernels once the host marks the solver
        compiled. The trial, the accept and the time-stepping policy stay eager. The layout
        therefore wraps nothing else.

        Returns:
            The compile layout.
        """
        return CompileLayout(
            arm="finite_volume_kernels", compiled=["transform_kernels"]
        )

    @override
    def kernel_compile_scope(self) -> AbstractContextManager[None]:
        """
        Return an empty scope, because the solver does not compile the whole step.

        :meth:`_single_step_physics_enter` and the reframe scope the compiled kernels of the
        candidate step. The rest of it stays eager: the time-stepping policy, the
        diagnostics and the face pass loop.

        Returns:
            A context manager that does nothing.
        """
        return nullcontext()

    # -------------------------------------------------------------------------------- #
    #                                  INITIAL STATE                                   #
    # -------------------------------------------------------------------------------- #

    @override
    def initialize_from_primitives(
        self,
        observables: Mapping[str, Tensor],
        mesoscopic: Mapping[str, Tensor] | None = None,
    ) -> Fields:
        """
        Build the carrier of an initial condition given as live observables.

        The observables are the mass of the physics (``density`` of a gas) and ``temperature``,
        both ``(1, 1, *spatial)``, and ``velocity``, ``(1, lattice.D, *spatial)``. A
        physics that is not a gas has no temperature to state. Its frame temperature is
        derived from the observables, as ``P0 / h`` for shallow water.
        :func:`~neurde.initialization.primitives.field_axes` promotes the mesh-native group
        initial conditions, through :func:`~neurde.initialization.primitives.paint_observables`.
        Any other field that the physics declares, such as a bed under shallow water, rides
        on the carrier as given.

        The carrier holds the observables only. The rollout seeds the populations, as it does
        for the LBM
        (:meth:`~neurde.solver.base.kinetic_solver.KineticSolver.prepare_initial_state`).

        Args:
            observables: The observables of the initial condition.
            mesoscopic: The mesoscopic variables of the initial condition. ``None`` has
                none.

        Returns:
            The carrier with the observables and no populations.
        """
        mass = self.kinetics.populations.mass_observable
        completed_observables = {
            **observables,
            mass: observables[mass],
            "velocity": observables["velocity"],
            "temperature": (
                observables["temperature"]
                if "temperature" in observables
                else self.kinetics.get_frame_temperature(observables)
            ),
        }
        self.kinetics.pressure(completed_observables)
        # The catalog, not a bare carrier: without it `for_recording` has no
        # allowlist and a rollout writes this solver's private equilibrium
        # stamps to disk as if they were results.
        return self.make_fields(
            dists={}, mesoscopic=mesoscopic or {}, observables=completed_observables
        )

    @override
    def after_seed(self, fields: Fields, *, settled: bool = False) -> None:
        """
        Reset the half-step offset and the telemetry of a fresh start.

        The first step moves the seeded populations by its own half source, so there is no
        offset yet. There is also no telemetry from an earlier run. Populations from the
        consistent initialization are the exception. Their non-equilibrium part is that of
        a step of the run, so it holds the offset of the stored populations already, and
        the first step must not move them again.

        Args:
            fields: The seeded carrier. Unused.
            settled: Whether the populations come from the consistent initialization.
        """
        del fields
        self.force_applicator.reset_state()
        self.force_applicator.unoffset = not settled

    @override
    def matched_moments(
        self, parts: Sequence[torch.Tensor], *, start: Fields
    ) -> list[torch.Tensor]:
        """
        Give populations the conserved moments that a start asks for.

        The non-equilibrium part of a step has moments of its own. The method takes them out
        through the equilibrium. It reads the observables that the populations give, builds the
        equilibrium of the observables that make up the difference, and adds it. Repeated passes
        leave the difference at round-off. The stored populations are short of the physical
        observables by the moments of the sources that the step staged at the start, so the
        observables are read with that shift, as the recovery of a step reads them.

        Args:
            parts: One tensor for each population of the physics.
            start: The carrier that holds the initial observables and their equilibria.

        Returns:
            The populations with the conserved moments that *start* asks for, in the order
            of *parts*.

        Raises:
            IterationRefusedError: If a cell holds more non-equilibrium moment than its observables
                can take, so that the miss after the last pass is above ``MOMENT_LIMIT``.
        """
        populations = self.kinetics.populations.populations
        neq = [
            part - start.dists[population.equilibrium]
            for part, population in zip(parts, populations, strict=True)
        ]
        shift = self.staged_force_shift(at="cell")
        reference = start.clone()
        unchanged = dict(reference.observables)
        for population, equilibrium in zip(
            populations,
            self.kinetics.equilibrium_populations(start.observables).values(),
            strict=True,
        ):
            reference.dists[population.label] = equilibrium
        self.kinetics.conserved_from_pops(reference)
        held = {
            name
            for name, value in reference.observables.items()
            if name in start.observables
            and value is not unchanged[name]
            and float((value - start.observables[name]).abs().amax())
            <= MOMENT_REFERENCE * float(start.observables[name].abs().amax())
        }
        target: dict[str, torch.Tensor] = {}
        result = list(parts)
        tolerance = 8.0 * self.numeric.eps
        for step in range(MOMENT_PASSES + 1):
            probe = start.clone()
            for population, part in zip(populations, result, strict=True):
                probe.dists[population.label] = part
            self.kinetics.conserved_from_pops(probe, shift=shift)
            off = scale = 0.0
            for name in held:
                miss = probe.observables[name] - start.observables[name]
                target[name] = target.get(name, start.observables[name]) - miss
                off = max(off, float(miss.abs().amax()))
                scale = max(scale, float(start.observables[name].abs().amax()))
            if off <= tolerance * scale:
                break
            if step == MOMENT_PASSES:
                if off > MOMENT_LIMIT * scale:
                    raise IterationRefusedError(
                        f"the populations of the start miss the initial observables by {off / scale:.1e} "
                        f"of their size after {MOMENT_PASSES} passes: a cell holds more "
                        "non-equilibrium moment than its observables can take"
                    )
                break
            observables = {**start.observables, **target}
            equilibria = self.kinetics.equilibrium_populations(observables)
            result = [
                part + equilibria[population.label]
                for part, population in zip(neq, populations, strict=True)
            ]
        return result

    @override
    @contextmanager
    def unobserved(self) -> Generator[None]:
        """
        Take the step observer away while the block runs.

        The solver has the observer back when the block ends, also when it raises.

        Yields:
            Nothing.
        """
        observer = self.observer
        self.observer = None
        try:
            yield
        finally:
            self.observer = observer

    @override
    def after_runtime_control(self, fields: Fields | None = None) -> None:
        """Recenter the half-step shift of a driven law that control may have moved."""
        if fields is not None:
            self.force_applicator.recenter(fields)

    # -------------------------------------------------------------------------------- #
    #                                      SETUP                                       #
    # -------------------------------------------------------------------------------- #

    def setup_finite_volume_solver(
        self,
        *,
        config: FiniteVolumeSolverConfig,
    ) -> None:
        """
        Resolve the step work, the diagnostics and the frame map.

        Args:
            config: The ``case.solver`` block.
        """
        # Collide / advect / finalize staging for the trial in flight. The step
        # produces populations and observables; this is the scaffolding it used, so it
        # is the solver's rather than the carrier's.
        self.work = FiniteVolumeStepWork()
        self._physics_compile_cm: AbstractContextManager[None] | None = None

        if self.physics.populations.has_gas_energy:
            validate_finite_volume_prandtl(
                float(self.kinetics.thermodynamics.prandtl), dtype=self.numeric.dtype
            )
        self.diagnostics = StabilizerDiagnostics()
        self.diagnostics.reset_for_run(telemetry_enabled=config.stabilizer_telemetry)
        self.frames = FixedFrameMap(
            self.numeric,
            self.kinetics,
            tuple(range(self.context.grid.D, self.lattice.D)),
        )

    def setup_kinetics(
        self, equilibrium_closures: Mapping[str, ClosureConfig] | None
    ) -> Kinetics:
        """
        Build the finite-volume population model of this run.

        The model holds the velocity set of the Grad contract of each population, the gauge,
        and the equilibrium component of each population (:meth:`setup_equilibriums`, bound
        to ``self.equilibria``). A solver that advects the ``"finite_volume"`` populations builds it
        once.

        Args:
            equilibrium_closures: The configured equilibria of the run. The equilibria of
                the model fill in where it names none.

        Returns:
            The kinetics.
        """
        physics = self.physics
        model = physics.populations
        lattice_map = self.population_lattice_map()
        self.equilibria = self.setup_equilibriums(
            model.equilibrium_closures_under(equilibrium_closures),
            NO_CHECKPOINTS,
            lattices={
                population.label: lattice_map.for_contract(population.grad_contract)
                for population in model.populations
            },
        )
        frame = FixedGauge(self.lattice.reference_temperature)
        for equilibrium in self.equilibria.values():
            equilibrium.use_gauge(frame)
        return Kinetics(
            numeric=self.numeric,
            physics=physics,
            lattice_map=lattice_map,
            gauge=frame,
            equilibria=self.equilibria,
        )

    def population_lattice_map(self) -> PopulationLatticeMap:
        """
        Build the lattice of each Grad contract.

        The lattices come from ``physics.physics.population_lattices``.

        Returns:
            The lattices by contract. A contract with no override takes the primary lattice.

        Raises:
            ValueError: If an override lattice has non-zero shifts.
        """
        primary = self.lattice
        physics = self.physics
        overrides = physics.population_lattice_overrides
        by_contract: dict[GradPopulationContract, Lattice] = {
            GradPopulationContract.F: primary
        }

        for contract in physics.populations.contracts:
            if contract == GradPopulationContract.F:
                continue
            cfg = overrides.get(contract)
            if cfg is None:
                by_contract[contract] = primary
                continue
            lat = get_lattice(cfg, self.numeric, logger=self.logger)
            if lat.is_shifted:
                raise ValueError(
                    "the finite-volume populations require zero lattice.shifts on "
                    f"population_lattices[{contract.value!r}]; "
                    f"got {lat.shifts.detach().cpu().tolist()!r}."
                )
            require_lattice(
                lat,
                spatial_dim=self.context.grid.D,
                min_hermite_order=3,
            )
            by_contract[contract] = lat

        for contract in GradPopulationContract:
            by_contract.setdefault(contract, primary)

        return PopulationLatticeMap.from_contracts(primary, by_contract)

    def setup_porous_viscosity(
        self, effective: EffectiveViscosityConfig | None
    ) -> PorousViscosity | None:
        """
        Build the viscosity of the run's medium (:class:`PorousViscosity`).

        The step carries the medium in the pore variables. The physics must therefore be a
        porous variant (:class:`~neurde.porous.physics.PorousPhysics`). The effective viscosity
        must be a ratio that the step can read from the cells.

        Args:
            effective: The effective viscosity of the case. ``None`` states none.

        Returns:
            The viscosity. ``None`` in a clear fluid.

        Raises:
            ValueError: If the case states an effective viscosity and has no porous medium,
                or if the effective viscosity is not the ``bruggeman`` ratio.
        """
        if self.context.grid.porous_medium is None:
            if effective is not None:
                raise ValueError(
                    "case.subgrid.effective is the viscosity of a porous medium, and "
                    "the case has none"
                )
            return None
        physics = self.physics
        assert isinstance(physics, PorousPhysics)
        if effective is not None and not isinstance(
            effective, BruggemanEffectiveViscosity
        ):
            raise ValueError(
                f"case.subgrid.effective {effective.type!r} is a learned closure of "
                "the lattice step; the finite-volume step takes the 'bruggeman' ratio"
            )
        return PorousViscosity(
            self.numeric,
            physics,
            effective,
            mass_observable=self.kinetics.populations.mass_observable,
        )

    @override
    def validate_lattice(self) -> None:
        """
        Refuse a shifted lattice and a lattice that does not fit the mesh.

        A finite-volume run reconstructs on the set and does not stream on it.

        Raises:
            ValueError: If the lattice has non-zero shifts.
        """
        if self.lattice.is_shifted:
            raise ValueError(
                "finite-volume solver requires zero lattice.shifts; "
                f"got {self.lattice.shifts.detach().cpu().tolist()!r}. "
                "A finite-volume run applies no global LBM shift."
            )
        # The mesh dimension may be lower than lattice.D (1-D on D2Q16 with a
        # transverse pin), so the velocity set is checked against the mesh.
        require_lattice(
            self.lattice,
            spatial_dim=self.context.grid.D,
            min_hermite_order=self.population_model.min_hermite_order,
        )

    # -------------------------------------------------------------------------------- #
    #                                      UNITS                                       #
    # -------------------------------------------------------------------------------- #

    @override
    def declare_units(self) -> None:
        """Add this solver's units: the physics' populations, then the forcing's."""
        super().declare_units()
        ctx = self.context
        D = ctx.grid.D
        model = self.population_model
        # A gas physics that declares the heat flux's time for the lattice step has done it
        # for this one; the others get it here.
        thermal = model.has_gas_energy and "thermal_time" not in {
            spec.name for spec in ctx.physics_cls.variables(D)
        }
        ctx.declare(
            (
                *self.population_variables(model, D),
                *(
                    viscous_time_variable(label, owner=type(self).__name__)
                    for label in model.labels
                ),
                *(
                    [thermal_time_variable(owner=type(self).__name__)]
                    if thermal
                    else []
                ),
                *forcing_variables(D),
            ),
            dict.fromkeys((*model.labels, *model.equilibria)),
        )

    @override
    def enter_solver_units(self) -> None:
        """Enter solver units and move the numbers of the face specs into them."""
        super().enter_solver_units()
        if self.boundary.faces:
            self._case_boundary = self.boundary
            scales = SolverScales.of(
                self.context.units,
                self.context.units.conversion,
                mass_observable=self.kinetics.populations.mass_observable,
            )
            self.boundary = replace(
                self.boundary,
                faces={
                    axis: (
                        in_solver_units(low, scales),
                        in_solver_units(high, scales),
                    )
                    for axis, (low, high) in self.boundary.faces.items()
                },
            )

    @override
    def leave_solver_units(self) -> None:
        super().leave_solver_units()
        if self._case_boundary is not None:
            self.boundary, self._case_boundary = self._case_boundary, None

    # -------------------------------------------------------------------------------- #
    #                                     FORCING                                      #
    # -------------------------------------------------------------------------------- #

    def physical_source(self, observables: Mapping[str, Tensor]) -> MomentSource:
        """
        Return the sources of the physics and the viscous force of a porous medium.

        The sources are those at *observables*.

        The physics states its sources with the gradient of this grid.

        Args:
            observables: The observables of the cells.

        Returns:
            The sources. They are empty when there are none.
        """
        physical = self.physics.physical_source(observables, self.gradient)
        if self.porous_viscosity is None:
            return physical
        return physical + self.porous_viscosity.source(observables, self.gradient)

    def law_response(self, observables: Mapping[str, Tensor]) -> Tensor | None:
        """
        Compute the acceleration response of the forcing law.

        The response is for the velocity that the step carries.

        A law reads the stated variables, and its force is the momentum density's. The
        acceleration of the pore velocity ``w = u / eps`` is therefore ``F / rho~``. Its slope
        in ``w`` is the slope of the law in ``u`` times ``eps rho / rho~``. That factor is 1 to
        the fluctuation of the density. The response of the law is then the response of the
        step.

        Args:
            observables: The observables of the cells in the variables of the step.

        Returns:
            The response at *observables*. ``None`` where the law has none, or when there is
            no law.
        """
        law = self.forcing_term
        if law is None:
            return None
        return law.acceleration_response(self.stated_observables(observables))

    def staged_zeroth(self, observables: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """
        Compute the rates of the zeroth moments beyond momentum and energy.

        The physics adds to these moments.

        An example is the decay of a cleaning scalar. The step stages the rates at the
        start, like the other sources.

        Args:
            observables: The observables of the cells.

        Returns:
            The rates by moment name.
        """
        return dict(self.physical_source(observables).zeroth)

    def staged_force(self) -> StagedForce | None:
        """
        Collect the sources that the step staged on the cells.

        Returns:
            The staged force. ``None`` when the step staged none.
        """
        scratch = self.work.scratch
        if scratch is None or scratch.grid_source_dt is None:
            return None
        if (
            scratch.grid_acceleration is None
            and scratch.grid_energy_source is None
            and scratch.grid_zeroth is None
        ):
            return None
        return StagedForce(
            dt=scratch.grid_source_dt,
            acceleration=scratch.grid_acceleration,
            energy=scratch.grid_energy_source,
            response=scratch.grid_response,
            reference_velocity=scratch.grid_reference_velocity,
            zeroth={} if scratch.grid_zeroth is None else scratch.grid_zeroth,
        )

    def staged_force_shift(self, *, at: Literal["cell", "face"]) -> ForceShift | None:
        """
        Compute what the staged sources add to the transformed moments.

        The moments are those of the transformed populations.

        The shift is ``(dt/2) S`` for the cell populations ``phi~ = phi - (dt/2)(Omega + S)``.
        It is ``(dt/4) S`` for the interface ``phi_bar``, whose half step is ``h = dt/2``
        [@Shang2021, Eq. 19].

        Args:
            at: The place of the populations, ``"cell"`` or ``"face"``.

        Returns:
            The shift. ``None`` when the step staged no source.
        """
        force = self.staged_force()
        return None if force is None else force.shift(at)

    # -------------------------------------------------------------------------------- #
    #                                      WALLS                                       #
    # -------------------------------------------------------------------------------- #

    def move_walls(
        self,
        fields: Fields,
        *,
        centers: Mapping[str, Mapping[str, float]],
        params: Mapping[str, Mapping[str, float]],
        velocities: Mapping[str, Mapping[str, float]],
    ) -> None:
        """
        Move the wall obstacles that a runtime control drives.

        The method also updates *fields* to the gas that the walls leave.

        The face of a moving wall passes the gas that it sweeps in the face pass
        (:class:`~neurde.solver.finite_volume.boundaries.walls.WallFaces`). A wall that advances into
        the gas compresses it. A wall that retreats draws an expansion. The fluid cells that
        an obstacle covers are dropped. The solid cells that it uncovers take the state of
        their fluid neighbours. The work of the wall is the energy flux of its moving face,
        which the ghost carries.

        Args:
            fields: The cell carrier, updated in place.
            centers: The new centre of each obstacle in cells on the global grid, by the
                ``control_id`` of the obstacle and then by axis component.
            params: The new parameters of each obstacle in cells, by the ``control_id`` of
                the obstacle and then by dotted name.
            velocities: The wall velocity of each obstacle in solver units, by the
                ``control_id`` of the obstacle and then by component. An obstacle in
                *centers* or *params* with no velocity has its wall at rest again.

        Raises:
            TypeError: If the run has no wall obstacles.
            ValueError: If the transport is semi-Lagrangian, which does not move a wall.
        """
        walls = self.obstacles.walls
        if walls is None:
            raise TypeError("the run has no wall obstacles to move")
        if isinstance(self.transport, SemiLagrangianTransport):
            raise ValueError(
                "a wall of the semi-Lagrangian transport does not move: its ghost cells "
                "are found once for the obstacle where it stands"
            )
        transfer = walls.move(
            centers=centers,
            params=params,
            velocities=velocities,
            layout=self.context.layout,
        )
        if not transfer.moved:
            return
        observables = fields.observables
        changed = walls.transfer_gas(observables, transfer)
        self.kinetics.pressure(observables)
        fields = self.compute_equilibrium_populations(fields)
        apply_blanked_populations_from_equilibrium(
            fields, populations=self.physics.populations, solid_mask=changed
        )
        self.recording_geometry_changed()

    def restore_walls(self, poses: Mapping[str, ObstaclePose]) -> None:
        """
        Put the wall obstacles where a checkpoint had them.

        See :meth:`GhostWalls.restore`.

        Args:
            poses: The pose of each wall obstacle by its ``control_id``.

        Raises:
            TypeError: If the run has no wall obstacles.
        """
        walls = self.obstacles.walls
        if walls is None:
            raise TypeError("the run has no wall obstacles to restore")
        walls.restore(poses)
        self.recording_geometry_changed()

    def blanked_solid_mask(self) -> torch.Tensor | None:
        """
        Collect the blanked solid cells of the obstacles.

        Returns:
            A boolean mask of the solid cells. ``None`` with no obstacles.
        """
        manager = self.obstacles.immersed
        blanked = None if manager is None else manager.blanked_solid_mask()
        walls = self.obstacles.walls
        if walls is None:
            return blanked
        solid = walls.solid
        return solid if blanked is None else (solid | blanked.to(solid.device))

    # -------------------------------------------------------------------------------- #
    #                                 GRID AND FIELDS                                  #
    # -------------------------------------------------------------------------------- #

    @property
    def population_model(self) -> FiniteVolumePopulationModel:
        """The populations that the physics of the run advects in this solver."""
        model = self.context.physics_cls.populations
        assert isinstance(model, FiniteVolumePopulationModel)
        return model

    def gradient(self, field: Tensor) -> Tensor:
        """
        Compute the gradient of a cell-centred scalar *field* on this grid.

        A physics writes its own source with this gradient
        (:meth:`~neurde.physics_schemes.base.physics.BasePhysics.physical_source`).

        Args:
            field: The scalar field, ``(B, 1, *spatial)``.

        Returns:
            The gradient, with one channel for each axis.
        """
        return gradient(
            field, spacing=self.context.grid.spacings, periodic=self.periodic
        )

    @override
    def partials(self, field: Tensor) -> Partials:
        """
        Return the central differences of *field* along each axis.

        These are the derivatives that a calculator of a curl or a divergence takes
        (:func:`~neurde.utils.differences.finite_difference`).

        Args:
            field: The field, ``(B, C, *spatial)``.

        Returns:
            The partial derivatives along each axis.
        """
        return central_partials(
            field, periodic=self.periodic, spacing=self.context.grid.spacings
        )

    def face_maps(self) -> dict[str, FaceMap]:
        """
        List the cell maps that the faces of a step leave, by name.

        Returns:
            The map of the blended faces of the limiter, if the physics has one, and the
            maps of the transport.
        """
        maps = dict(self.transport.cell_maps)
        if self.limiter is not None:
            maps[self.limiter.blended.cell_map_key] = self.limiter.blended
        return maps

    @override
    def fluid_mask(self) -> torch.Tensor | None:
        """Mask the cells that no wall or blanked obstacle holds."""
        solid = self.blanked_solid_mask()
        return None if solid is None else ~solid

    # -------------------------------------------------------------------------------- #
    #                             RECORDING AND TELEMETRY                              #
    # -------------------------------------------------------------------------------- #

    # --- the host's telemetry protocol, assembled from ``self.metrics`` -----------

    @override
    def begin_step_statistics(self, *, log_every_n: int) -> None:
        if log_every_n > 0:
            self.metrics.enable_telemetry()

    def rollout_record_step_metrics(
        self, *, accepted_step: int, fields: Fields
    ) -> None:
        """
        Record the step metrics of an accepted step on the simulation statistics.

        Args:
            accepted_step: The index of the accepted step. Unused.
            fields: The carrier. Unused.
        """
        del accepted_step, fields
        sim_stats = self.simulation_statistics
        if sim_stats is None or sim_stats.log_every_n <= 0:
            return
        sim_stats.record("finite_volume.step", self.metrics.finite_volume_step())

    def rollout_snapshot_suffix(
        self,
        *,
        accepted_step: int,
        t: float,
        fields: Fields,
    ) -> str:
        """
        Return the time step and the Courant number for the snapshot line.

        Args:
            accepted_step: The accepted steps taken so far. Unused.
            t: The time of the snapshot. Unused.
            fields: The carrier after the step. Unused.

        Returns:
            The text ``dt=… cfl=…`` of the last step.
        """
        del accepted_step, t, fields
        step = self.metrics.finite_volume_step()
        return f"dt={format_metric_value(step.dt)} cfl={format_metric_value(step.cfl)}"

    @override
    def record_level(
        self,
        recorder: ResultRecorder,
        accepted_step: int,
        fields: Fields,
        pred_length: int,
    ) -> None:
        # The time axis projects against the case's end time.
        t, dt = clock_in_case_units(self, fields.observables)
        # The file's time axis is the run's, so a resumed segment indexes it from where
        # the last one stopped; `record_results` adds that offset itself.
        file_step = recorder.rollout_io.global_step_index(accepted_step)
        recorder.note_time_axis_dt(dt)
        if recorder.save_results:
            recorder.ensure_time_axis_capacity(file_step, current_time=t)
        pred_length = recorder.rollout_io.pred_length or pred_length
        super().record_level(recorder, accepted_step, fields, pred_length)
        recorder.note_time_axis_saved(file_step)

    @override
    def on_rollout_finished(
        self,
        recorder: ResultRecorder,
        *,
        stop_reason: str,
        fields: Fields,
    ) -> None:
        super().on_rollout_finished(recorder, stop_reason=stop_reason, fields=fields)
        t, _ = clock_in_case_units(self, fields.observables)
        recorder.stage_rollout_summary(
            accepted_steps=recorder.rollout_io.global_step_index(
                self.rollout_stats.accepted_steps
            ),
            stop_reason=stop_reason,
            elapsed_time=t,
        )

    @override
    def recording_geometry(self) -> RecordingGeometry:
        """Return the obstacle cells and the faces of the resolved face map."""
        grid = self.context.layout.local_grid
        faces = self.boundary.faces
        solid, blanked, immersed = immersed_geometry(
            None if self.obstacles.walls is None else self.obstacles.walls.solid,
            self.obstacles.immersed,
        )
        return assemble_recording_geometry(
            grid,
            numeric=self.numeric,
            solid=solid,
            blanked=blanked,
            overlays=[
                *immersed,
                *(
                    face_overlays(faces, grid, device=self.numeric.device)
                    if faces
                    else []
                ),
            ],
        )

    # -------------------------------------------------------------------------------- #
    #                                 COMPONENT STATE                                  #
    # -------------------------------------------------------------------------------- #

    @override
    def stateful_components(self) -> dict[str, ComponentState]:
        found = super().stateful_components()
        found["step_policy"] = self.step_policy
        if self.forcing_term is not None:
            found["forcing_term"] = self.forcing_term
        found["finite_volume_work"] = self.work
        found["force_applicator"] = self.force_applicator
        return found

    @override
    def statistics_owners(self) -> dict[str, StatisticsOwner]:
        found = super().statistics_owners()
        found.update(self.face_maps())
        return found

    # -------------------------------------------------------------------------------- #
    #                                    REFINEMENT                                    #
    # -------------------------------------------------------------------------------- #

    @override
    def refinement_patch(
        self, config: PatchConfig, *, periodic_axes: Collection[int]
    ) -> Patch:
        """
        Build a box inside the domain, padded by whole coarse cells.

        The padding is as many whole coarse cells as a face reads past itself.

        Args:
            config: The patch configuration of the case.
            periodic_axes: The axes of the coarse level that wrap.

        Returns:
            The patch.
        """
        if (
            isinstance(self.transport, SemiLagrangianTransport)
            and self.transport.flux_read.cells_swept > 1
        ):
            raise NotImplementedError(
                f"the step sweeps up to {self.transport.flux_read.cells_swept} cells: a "
                "refined patch needs a flux register for a sweep of one cell"
            )
        ratio = config.ratio
        patch = Patch.of(
            config,
            counts=self.context.grid.counts,
            periodic_axes=periodic_axes,
            ghost=-(-self.transport.reach // ratio) * ratio,
        )
        FiniteVolumeHierarchy.require_interior(patch)
        return patch

    @override
    def refined_run[R: SolverRunConfig](self, run_cfg: R, patch: Patch) -> R:
        """
        Return the coarse run on the cells of the padded patch, open on every side.

        The hierarchy overwrites the padding from the coarse level before each step.

        Args:
            run_cfg: The coarse run.
            patch: The padded patch.

        Returns:
            The run of the patch level.
        """
        fine = refined_run(run_cfg, patch, counted_in_cells=False)
        face = {"low": {"type": "neuman"}, "high": {"type": "neuman"}}
        fine.case.boundary_conditions = BoundaryConditions.model_validate(
            {name: face for name in SPATIAL_AXIS_NAMES[: patch.dim]}
        )
        return fine

    @override
    def refine(self, fine: BaseSolver, patch: Patch) -> None:
        assert isinstance(fine, FiniteVolumeSolver)
        self.refinement = FiniteVolumeHierarchy(self, fine, patch)

    # -------------------------------------------------------------------------------- #
    #                                      CHECKS                                      #
    # -------------------------------------------------------------------------------- #

    @override
    def rollout_checks(self, fields: Fields) -> list[CheckResult]:
        """
        Check the populations' own conditions, where the gas is on the lattice's nodes.

        The check compares the temperature with the window that the populations resolve
        (:meth:`GradEquilibrium.rollout_check`).

        Args:
            fields: The carrier.

        Returns:
            The check results.
        """
        fluid = self.fluid_mask()
        rows = (
            equilibrium.rollout_check(fields, fluid)
            for equilibrium in self.equilibria.values()
            if isinstance(equilibrium, GradEquilibrium)
        )
        return [row for row in rows if row is not None]
