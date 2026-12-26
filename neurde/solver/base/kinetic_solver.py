# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define ``KineticSolver``, the base of the solvers that step on a velocity set.

The class holds the lattice, the physics and the collide/advect trial. It is a separate
file from ``solver.py`` because ``BaseSolver`` serves every family, a learned surrogate
included. This class holds only what a velocity set needs.
"""

from __future__ import annotations

import abc
from collections.abc import (
    Callable,
    Collection,
    Generator,
    Hashable,
    Mapping,
    Sequence,
)
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, ClassVar, override

import torch

from neurde.calculators import Calculator
from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.closure_base import ClosureConfig
from neurde.config.components.physics import PhysicsConfig
from neurde.context.context import NeurdeContext
from neurde.equilibrium_closures.base_equilibrium import EquilibriumSet
from neurde.fields import Fields, PartitionView
from neurde.fields.variables.catalog import VariableCatalog
from neurde.kinetic.equilibria import equilibrium_on_observables
from neurde.kinetic.populations import LBMPopulationModel, SolverFamily
from neurde.lattice import (
    Lattice,
    get_lattice,
    require_lattice,
)
from neurde.logging.stdio import NeurdeProcessLog
from neurde.normalization import SOLVER_UNITS
from neurde.physics_schemes import get_physics
from neurde.physics_schemes.base.offsets import check_reference_offsets
from neurde.physics_schemes.base.physics import BasePhysics
from neurde.porous.physics import PorousPhysics, porous_family
from neurde.runtime.distributed.process import ProcessConfig
from neurde.simulation.cell_maps import cell_map_producers, resolve_cell_maps_policy
from neurde.solver.base.consistent_seed import ConsistentSeed
from neurde.solver.base.convection_reference import ConvectionReference
from neurde.solver.base.rollout import KineticRollout
from neurde.solver.base.solver import BaseSolver
from neurde.utils.newton.warm_start import BULK
from neurde.utils.nvtx import nvtx_range

if TYPE_CHECKING:
    from neurde.config.components.io import IOConfig
    from neurde.config.components.plots import PlotsConfig
    from neurde.config.components.runtime_logging import RuntimeLoggingConfig
    from neurde.config.run_models import SolverRunConfig
    from neurde.fields.recording import RecordingPayload
    from neurde.forcing import ForcingLaw
    from neurde.io.gather.recorder import ResultRecorder
    from neurde.obstacles.case_obstacles import CaseObstacles
    from neurde.simulation.protocols import StatisticsOwner
    from neurde.solver.base.compile_layout import CompileLayout
    from neurde.solver.base.obstacles import Obstacles
    from neurde.solver.base.protocols import ComponentState
    from neurde.utils.cell_set import CellSet
    from neurde.utils.newton.warm_start import LambdaWarmStart


class KineticSolver(BaseSolver, abc.ABC):
    """
    A solver that steps on a velocity set.

    Its trial is collide, communicate, advect. A trial collides, communicates and
    advects, then settles the observables and the equilibria. The accept policy decides
    whether the candidate becomes an accepted step. Lattice Boltzmann and the
    finite-volume families differ in the hooks below and in their policy object, not in
    the order.

    The velocity set belongs to this class. ``__init__`` builds ``lattice`` from the
    lattice config of the run, in the precision of the context and on its device, once.
    Every component that the family builds steps on that object. The context only reads
    what the lattice class states. ``__init__`` builds ``physics`` on that set, in the
    context, at its end, after the solver has declared its units. A family builds its
    own components after that, in its own ``__init__``.

    This is the half of a solver that assumes a velocity set and a physics. A learned
    surrogate has neither and implements :meth:`BaseSolver.step` itself. The trial
    therefore lives here and not on the shared base. See
    ``docs/kinetic-theory/solver-and-run.qmd``.

    Args:
        context: The finished context that the solver is built on.
        lattice_config: The lattice that the run authored.
        physics_config: The physics block of the case.
        process_config: The process and rank settings.
        logger: The process log.

    Attributes:
        kinetic_method: ``True``. A rollout file describes the velocity set, the
            physics and the obstacles.
        rollout: The rollout class, :class:`~neurde.solver.base.rollout.KineticRollout`.
        lattice: The velocity set that this solver steps on, built once in ``__init__``.
        compile_layout: Which stages ``torch.compile`` wraps, once compiled. ``None``
            while eager.
        solver_family: Which populations this solver advects. It picks the population model of
            the physics.
        physics: The physics, built in ``setup_physics`` at the end of ``__init__``.
        porous: The physics as the porous variant of a case with a ``porous_medium``, and
            ``None`` for a clear fluid. It maps a stated state to the pore variables that
            the step carries.
        output_calculator: The derived diagnostics that the case asked for under
            ``output_variables``, such as the vorticity. They are computed after the
            observables of every step. ``None`` when the case asked for none.
        lattice_config: The lattice that this run authored. A component built on a set
            of its own reads it.
        equilibria: The equilibrium component of each population, by label
            (:meth:`setup_equilibriums`).
        obstacles: The obstacles that this solver steps.
        forcing_term: The forcing law of the solver. ``None`` for a run without forcing.
        convection: The convective reference of the solver, a speed and a crossing time.
    """

    kinetic_method: ClassVar[bool] = True
    takes_population_corrector: ClassVar[bool] = True
    """Whether a start can take the analytic non-equilibrium part that a case's
    initializer states (:meth:`seed_populations_from_observables`)."""
    rollout: ClassVar[type] = KineticRollout
    # A kinetic solver always has a velocity set, a physics and obstacles, where the base
    # solver's are `None` for a learned surrogate that has none: a narrowing that is
    # written once, in `__init__`, and never back to `None`.
    lattice: Lattice  # ty: ignore[incompatible-mutable-override]
    compile_layout: CompileLayout | None
    solver_family: ClassVar[SolverFamily]
    physics: BasePhysics[Any]  # ty: ignore[incompatible-mutable-override]
    porous: PorousPhysics | None
    output_calculator: Calculator | None
    lattice_config: LatticeConfig
    equilibria: EquilibriumSet
    obstacles: Obstacles[Any, Any]  # ty: ignore[incompatible-mutable-override]
    forcing_term: ForcingLaw[Any] | None

    # -------------------------------------------------------------------------------- #
    #                                   CONSTRUCTION                                   #
    # -------------------------------------------------------------------------------- #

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
        super().__init__(
            run_cfg,
            context=context,
            process_config=process_config,
            obstacles=obstacles,
            logger=logger,
            site=site,
        )
        self.compile_layout = None
        self.lattice_config = run_cfg.simulation.lattice
        self.lattice = get_lattice(self.lattice_config, context.numeric, logger=logger)
        self.convection = ConvectionReference()
        self.declare_units()
        self.validate_lattice()
        self.setup_physics(run_cfg.simulation.physics, lattice=self.lattice)

    # -------------------------------------------------------------------------------- #
    #                                     THE STEP                                     #
    # -------------------------------------------------------------------------------- #

    @override
    def trial(self, fields: Fields) -> tuple[bool, Fields]:
        """
        Take one integration trial of this level.

        The time-stepping policy owns everything that is not physics: the backup, the
        time step, and whether the candidate becomes an accepted step. The solver
        families therefore differ in a policy object and not in this method.

        Args:
            fields: The carrier that the trial starts from.

        Returns:
            Whether the policy takes the trial, and the carrier.
        """
        with nvtx_range("begin_trial"):
            backup = self.step_policy.begin_trial(fields)

        with nvtx_range("collide_advect"):
            fields = self.single_step_collide_advect(fields)
        with nvtx_range("domain_faces"):
            fields = self._single_step_domain_faces(fields)
        with nvtx_range("post_stream"):
            fields = self._single_step_post_stream(fields)
        with nvtx_range("post_advect"):
            fields = self._single_step_post_advect(fields)

        with nvtx_range("judge"):
            accepted, fields = self.step_policy.judge(backup, fields)
        return accepted, fields

    def single_step_collide_advect(
        self,
        fields: Fields,
    ) -> Fields:
        """
        Collide, communicate the halos, and advect.

        The step does not apply boundary conditions. The trial calls
        :meth:`_single_step_domain_faces` for the domain faces after this method. The LBM
        override applies immersed obstacles in :meth:`_single_step_post_stream`, so they
        stay off the ``torch.compile`` graph.

        Args:
            fields: The carrier of the trial.

        Returns:
            The carrier after the advect.
        """
        self._single_step_physics_enter()
        try:
            with nvtx_range("collide"):
                fields = self.collide(fields)

            with nvtx_range("comm"):
                self._single_step_comm(fields.dists, fields.mesoscopic)
            self.dd_debug.stage("after_comm")
            with nvtx_range("advect"):
                fields = self.advect(fields)
        finally:
            self._single_step_physics_exit()
        return fields

    def _single_step_physics_enter(self) -> None:
        """Optional enter hook before the physical trial."""

    def _single_step_physics_exit(self) -> None:
        """Optional exit hook after the physical trial."""

    def _single_step_comm(
        self,
        dists: PartitionView,
        mesoscopic: PartitionView,
    ) -> tuple[PartitionView, PartitionView]:
        return dists, mesoscopic

    def _single_step_domain_faces(self, fields: Fields) -> Fields:
        """Optional post-stream domain-face BCs (LBM: Neumann, sponge, outflow, …)."""
        return fields

    def _single_step_post_stream(self, fields: Fields) -> Fields:
        """Post-stream hook after advect, before the finalize (LBM: obstacles)."""
        return fields

    def _single_step_post_advect(self, fields: Fields) -> Fields:
        """Post-advect observables and equilibrium populations (always eager)."""
        with nvtx_range("observables"):
            if self.post_advect_observables_ready(fields):
                self.compute_observables(fields)
        with nvtx_range("equilibrium"):
            fields = self.compute_equilibrium_populations(fields)
        self.dd_debug.stage("after_equilibrium")
        return fields

    @abc.abstractmethod
    def collide(self, fields: Fields) -> Fields:
        """
        Collide the populations of the carrier.

        Args:
            fields: The carrier of the trial.

        Returns:
            The carrier after the collision.

        Raises:
            NotImplementedError: Always. Each family implements it.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def advect(self, fields: Fields) -> Fields:
        """
        Advect the populations of the carrier.

        Args:
            fields: The carrier of the trial.

        Returns:
            The carrier after the advect.

        Raises:
            NotImplementedError: Always. Each family implements it.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def compute_equilibrium_populations(self, fields: Fields) -> Fields:
        """
        Update the equilibrium populations of the carrier.

        The update is specific to the family, for a learned closure or a numeric equilibrium. The
        LBM version is
        :meth:`~neurde.solver.lbm.solver.LBMSolver.compute_equilibrium_populations`.
        The finite-volume version is
        :meth:`~neurde.solver.finite_volume.solver.FiniteVolumeSolver.compute_equilibrium_populations`.

        Args:
            fields: The carrier whose equilibria are rebuilt.

        Returns:
            The carrier with the new equilibria.

        Raises:
            NotImplementedError: Always. Each family implements it.
        """
        raise NotImplementedError

    def finalize_step_observables(self, fields: Fields) -> None:
        """
        Let the physics finalize the observables of the carrier after a step.

        Args:
            fields: The carrier of the step.
        """
        self._require_physics_lattice()
        self.physics.finalize_step_observables(fields)

    def merge_derived_observables(self, fields: Fields) -> None:
        """
        Add the derived diagnostics of the output calculator to the observables.

        Args:
            fields: The carrier of the step.
        """
        self._require_physics_lattice()
        if self.output_calculator is not None:
            self.output_calculator.apply(fields, self, partition="observables")

    def compute_observables(self, fields: Fields) -> PartitionView:
        """
        Finalize the observables of a step and merge the derived observables.

        Args:
            fields: The carrier of the step.

        Returns:
            The observables of the carrier.
        """
        self.finalize_step_observables(fields)
        self.merge_derived_observables(fields)
        return fields.observables

    def post_advect_observables_ready(self, fields: Fields) -> bool:
        """
        Tell whether the observables can be computed after the advect.

        Args:
            fields: The carrier of the trial. This method ignores it.

        Returns:
            ``True``. A family overrides it.
        """
        del fields
        return True

    @abc.abstractmethod
    def compile_core(self) -> CompileLayout:
        """
        Compile what this family compiles of its step, and say what was compiled.

        What stays eager is the family's. Those are the stages that a compiled graph
        would only recompile, or cannot hold.

        Returns:
            The layout of what the method compiled.

        Raises:
            NotImplementedError: Always. Each family implements it.
        """
        raise NotImplementedError

    # -------------------------------------------------------------------------------- #
    #                                  INITIAL STATE                                   #
    # -------------------------------------------------------------------------------- #

    @override
    def prepare_initial_state(
        self,
        fields: Fields,
        *,
        resume: bool,
        population_corrector: Callable[..., Any] | None = None,
    ) -> Fields:
        """
        Prepare the initial carrier of a rollout before the first step.

        The solver is already in the solver's units. An observable-only initial condition is
        seeded with populations. An initial condition that carries the observables only
        through its populations, as the LBM does, has them projected. The equilibria are
        rebuilt from the observables after the seed. That leaves the populations as they are,
        so an analytic non-equilibrium part survives. A resumed carrier is complete and
        is left alone. The patch of a refinement is then interpolated from the seeded
        carrier, or on a resume it is the checkpoint's.

        Args:
            fields: The initial carrier.
            resume: Whether the rollout resumes from a checkpoint.
            population_corrector: The analytic population corrector. ``None`` for none.

        Returns:
            The carrier to start from.
        """
        if not resume:
            if self.is_observable_only_ic(fields, resume):
                fields = self.seed_populations_from_observables(
                    fields, population_corrector=population_corrector
                )
            self.dd_debug.stage("before_initial_macroscopic")
            if self.needs_rollout_initial_observables():
                self.compute_observables(fields)
            self.dd_debug.stage("after_initial_macroscopic")
            self.dd_debug.stage("before_initial_equilibrium")
            fields = self.compute_equilibrium_populations(fields)
            self.dd_debug.stage("after_initial_equilibrium")
        if self.refinement is not None:
            self.refinement.seed(fields, resume=resume)
        return fields

    def initialize_from_primitives(
        self,
        observables: Mapping[str, torch.Tensor],
        mesoscopic: Mapping[str, torch.Tensor] | None = None,
    ) -> Fields:
        """
        Make the carrier of an initial condition given as live observables.

        The carrier holds the observables only, on the catalog of this solver. It also holds
        the *mesoscopic* fields that a model starts from, such as a stability scale. The
        rollout seeds the populations (:meth:`prepare_initial_state`).

        Args:
            observables: The observables, shape ``(B, C, *spatial)``.
            mesoscopic: The mesoscopic fields to start from. ``None`` means none.

        Returns:
            The carrier.
        """
        return self.make_fields(
            dists={}, mesoscopic=mesoscopic or {}, observables=observables
        )

    def seed_populations_from_observables(
        self,
        fields: Fields,
        *,
        population_corrector: Callable[..., Any] | None = None,
        settle: bool = True,
    ) -> Fields:
        """
        Build the initial populations from macroscopic observables alone.

        Case initial conditions hand over physical macroscopic fields only. The method
        therefore builds the populations inside the ``forward`` bracket of the solver, once
        the units are converted. The start is the equilibrium of the observables, and then one of
        two non-equilibrium parts:

        * With a ``population_corrector`` (the one that the case's initializer registers,
          bound by ``load_initialize``), the part is the analytic one that the corrector
          receives the lattice-frame observables for.
        * Without one, the part is that which the step of the solver keeps.
          :class:`~neurde.solver.base.consistent_seed.ConsistentSeed` iterates the step
          with the initial observables held, which needs no gradient and no corrector.

        Args:
            fields: The carrier of an observable-only initial condition.
            population_corrector: The analytic corrector. It returns a correction for
                each population label. ``None`` for none.
            settle: Whether to iterate the step. ``False`` leaves the equilibrium of the
                observables. The patch of a refinement seeds placeholder observables that the
                interpolated populations replace, and it asks for ``False``.

        Returns:
            The carrier with its populations.

        Raises:
            ValueError: If a corrector was given to a solver that cannot take one, or if a
                correction has a different shape from its population.
            TypeError: If the corrector does not return a dict.
            KeyError: If the corrector returns a label that the physics does not advect.
        """
        if population_corrector is not None and not self.takes_population_corrector:
            raise ValueError(
                f"{type(self).__name__} cannot take an initial population corrector: "
                "its correction is written for the LBM's population, and nothing has "
                "checked it against this solver's transformed populations. Drop the "
                "corrector of the case's initializer."
            )

        # The seed is built in lattice units, so observables that arrived in the
        # case's own system are converted first -- the carrier says which it is --
        # and the context is in the solver's units while the equilibria are built.
        # Inside a rollout the entry already moved it; a seed called on its own moves
        # it here, with what the physics derives from it, and brings both back.
        applied = self.normalize_units_data(fields, data=False)
        try:
            if applied.context_units:
                self.enter_solver_units()
            self.to_pore_variables(fields)
            fields = self.compute_equilibrium_populations(fields)
            physics = self.physics
            for population in physics.populations.populations:
                fields.dists[population.label] = fields.dists[
                    population.equilibrium
                ].clone()

            if population_corrector is not None:
                corrections = population_corrector(self, dict(fields.observables))
                if not isinstance(corrections, dict):
                    raise TypeError(
                        f"the initial population corrector returned "
                        f"{type(corrections).__name__}; it must return "
                        "{population_label: correction_tensor}."
                    )
                for label, correction in corrections.items():
                    if label not in fields.dists:
                        raise KeyError(
                            f"the initial population corrector returned a correction "
                            f"for '{label}', which this physics does not advect. "
                            f"Expected one of {sorted(physics.populations.labels)}."
                        )
                    if correction.shape != fields.dists[label].shape:
                        raise ValueError(
                            f"the initial population corrector returned a "
                            f"'{label}' correction of shape "
                            f"{tuple(correction.shape)}, but the equilibrium is "
                            f"{tuple(fields.dists[label].shape)}. A mismatched shape "
                            "would broadcast silently into a different physical state."
                        )
                    fields.dists[label] = fields.dists[label] + correction
            # The populations did not exist a moment ago; this built them, in this
            # solver's units, so this is what says so.
            fields.tagged(units=SOLVER_UNITS, partitions=("dists",))
            settled = False
            if settle and population_corrector is None:
                seed = ConsistentSeed(self)
                fields = seed.settle(fields)
                settled = seed.settled
            self.after_seed(fields, settled=settled)
            return fields
        finally:
            if applied.context_units:
                self.leave_solver_units()
                self.context.to_case_units()

    def after_seed(self, fields: Fields, *, settled: bool = False) -> None:
        """
        Start cold what belongs to one start of a family.

        The default does nothing.

        Args:
            fields: The seeded carrier.
            settled: Whether the populations come from the consistent initialization.
                They then hold the non-equilibrium part of a step of the run, and with it
                what that step puts on the stored populations.
        """
        del fields, settled

    @contextmanager
    def unobserved(self) -> Generator[None]:
        """
        Hide the steps of a block from the diagnostics of the solver.

        The consistent initialization steps the solver many times before the run starts.
        Those steps are not the run's, so an observer or a probe must not see them. The
        default solver has no diagnostics to hide them from.

        Yields:
            Nothing.
        """
        yield

    def matched_moments(
        self, parts: Sequence[torch.Tensor], *, start: Fields
    ) -> list[torch.Tensor]:
        """
        Give populations the conserved moments that a start asks for.

        The consistent initialization copies the non-equilibrium part of a step onto the
        equilibrium of the start. A family whose populations sit in a frame of the cell can
        find the copy with moments of its own, so that the observables of the populations are not
        the observables of the start. The populations of a start that has sources report their
        observables with the staged half step. The default has no frames and no half step in the
        populations, so they are what they were.

        Args:
            parts: One tensor for each population of the physics, in the frame of *start*.
            start: The carrier that holds the initial observables and their equilibria.

        Returns:
            The populations with the conserved moments that *start* asks for, in the order
            of *parts*.
        """
        del start
        return list(parts)

    def is_observable_only_ic(self, fields: Fields, resume_simulation: bool) -> bool:
        """
        Tell whether the rollout seeds populations from macroscopic observables.

        An observable-only initial condition arrives with no populations
        (``docs/utils/normalization.qmd``, "Initialization policy"). A resume arrives
        with a complete lattice-frame state and is never seeded again. A carrier that
        holds some of the advected labels but not all is neither. The method refuses it
        with a clear error and spares a later ``KeyError`` in the collide.

        Args:
            fields: The initial carrier.
            resume_simulation: Whether the rollout resumes from a checkpoint.

        Returns:
            ``True`` for an observable-only initial condition, ``False`` otherwise.

        Raises:
            ValueError: If the carrier holds some but not all of the advected
                populations.
        """
        if resume_simulation:
            return False
        dists = fields.dists
        if len(dists) == 0:
            return True
        missing = [label for label in self.dist_labels if label not in dists]
        if missing:
            raise ValueError(
                f"the initial condition supplied populations {sorted(dists)} but "
                f"is missing {missing}, which this physics advects. Either return "
                "every population, or return none of them and let the solver "
                "seed from the macroscopic observables (the observable-only contract; "
                "see docs/utils/normalization.qmd)."
            )
        return False

    def needs_rollout_initial_observables(self) -> bool:
        """
        Tell whether the rollout projects the initial observables from the populations.

        The LBM projects them. The finite-volume families carry them in the initial
        condition itself.

        Returns:
            ``True`` when the rollout projects the initial observables.
        """
        return False

    def stated_observables(
        self, observables: Mapping[str, torch.Tensor]
    ) -> Mapping[str, torch.Tensor]:
        """
        Return *observables* in the variables that a case states its state in.

        For a porous medium these are the superficial variables, which a forcing law reads.

        Args:
            observables: The observables of the cells in the variables of the step.

        Returns:
            The observables in the stated variables.
        """
        porous = self.porous
        if porous is None:
            return observables
        mass = self.physics.populations.mass_observable
        density, velocity = porous.superficial_variables(
            observables[mass], observables["velocity"], observables["porosity"]
        )
        return {**observables, mass: density, "velocity": velocity}

    # -------------------------------------------------------------------------------- #
    #                                      SETUP                                       #
    # -------------------------------------------------------------------------------- #

    def setup_physics(
        self,
        physics_config: PhysicsConfig,
        *,
        lattice: Lattice,
    ) -> None:
        """
        Build the physics shared by the kinetic solvers, in this context.

        The method also builds the output calculator and resolves the convective
        reference.

        Args:
            physics_config: The physics block of the case.
            lattice: The velocity set that the physics is bound to.
        """
        self.physics = get_physics(
            physics_config,
            lattice=lattice,
            context=self.context,
            solver_family=self.solver_family,
            logger=self.logger,
            variant=None if self.context.grid.porous_medium is None else porous_family,
        )
        self.porous = self.physics if isinstance(self.physics, PorousPhysics) else None
        requested = physics_config.output_variables
        self.output_calculator = None if requested is None else Calculator(requested)
        if self.output_calculator is not None:
            self.output_calculator.require_physics(self.physics)
            self.context.declare(
                self.output_calculator.variables(
                    self.context.grid.D, self.context.units
                ),
                self.output_calculator.unit_dimensions(),
            )
        self.convection = ConvectionReference.resolve(self.physics)
        self.convection.refresh(self.context.grid, self.context.numeric)
        check_reference_offsets(self.physics)

    def setup_equilibriums(
        self,
        equilibrium_configs: Mapping[str, ClosureConfig],
        site: CheckpointSite,
        *,
        lattices: Mapping[str, Lattice] | None = None,
    ) -> EquilibriumSet:
        """
        Build one equilibrium component for each configured population.

        Each component writes the key that its population declares for it. Each is on
        the velocity set that *lattices* gives its label. With none given, every
        population is on the ``lattice`` of this solver. A learned component keeps its
        checkpoints in a directory below *site* that its population names. A closure for
        a population that the physics does not have raises through
        ``refuse_foreign_equilibrium_closures``.

        Args:
            equilibrium_configs: The closure config of each population, by label.
            site: The checkpoint site of the components.
            lattices: The velocity set of each population, by label. ``None`` puts every
                population on this solver's lattice.

        Returns:
            The equilibrium components.
        """
        from neurde.equilibrium_closures import get_equilibriums

        populations = self.physics.populations
        if isinstance(populations, LBMPopulationModel):
            populations.refuse_foreign_equilibrium_closures(equilibrium_configs)
        labels = {label for label in equilibrium_configs if label in self.dist_labels}
        return get_equilibriums(
            equilibrium_configs=equilibrium_configs,
            lattice_config=self.lattice_config,
            logger=self.logger,
            lattice=self.lattice,
            lattices={
                label: self.lattice if lattices is None else lattices[label]
                for label in labels
            },
            equilibrium_keys={
                label: self.physics.populations.named(label).equilibrium
                for label in labels
            },
            context=self.context,
            site=site,
            physics=self.physics,
        )

    def validate_lattice(self) -> None:
        """
        Check the velocity set against what this family can stream on.

        Lattice Boltzmann streams along integer links. It needs an exactly streaming set
        of the dimension of the mesh. A finite-volume family needs a Hermite order
        instead and overrides this method. The method raises the refusal of
        ``require_lattice``.
        """
        require_lattice(
            self.lattice,
            spatial_dim=self.context.grid.D,
            exact_dim=True,
            exact_streaming=True,
        )

    def _require_physics_lattice(self) -> None:
        """Ensure the trial physics still owns this solver's lattice."""
        self.physics.require_bound_lattice(self.lattice)

    def equilibrium_dist_key(self, label: str) -> str:
        """
        Return the key of the equilibrium of a population in ``fields.dists``.

        Args:
            label: The label of the population.

        Returns:
            The key.
        """
        return self.physics.populations.named(label).equilibrium

    def assert_equilibrium_label(self, label: str, *, context: str) -> None:
        """
        Check that this solver has the equilibrium component of a population.

        Args:
            label: The label of the population.
            context: The name of the caller, for the error message.

        Raises:
            RuntimeError: If the physics has no such population, or the solver has no
                equilibria, or none for *label*.
        """
        if label not in self.dist_labels:
            raise RuntimeError(
                f"{context} requires physics population {label!r} "
                f"(dist_labels={list(self.dist_labels)!r})"
            )
        equilibria = self.equilibria
        if not equilibria:
            raise RuntimeError(f"{context} requires solver.equilibria")
        if label not in equilibria:
            raise RuntimeError(f"{context} requires solver.equilibria[{label!r}]")

    def equilibrium_at_observables(
        self,
        label: str,
        observables: Mapping[str, torch.Tensor],
        *,
        fields: Fields | None = None,
        warm_start: str | LambdaWarmStart | None = None,
        context: str,
    ) -> torch.Tensor:
        """
        Run an equilibrium on a scoped carrier cut from the observables.

        The method returns the population of the equilibrium. The equilibrium keeps
        its own regions, so nothing has to be threaded back. A solve that warms
        ``"inlet"`` has already updated ``"inlet"`` when it returns.

        Args:
            label: The label of the population.
            observables: The macroscopic fields, by name.
            fields: The live carrier that the observables were read from. The scoped
                carrier takes its unit and feature tags. ``None`` when the numbers are
                ones that the step just made, in the solver's frame.
            warm_start: The region that the equilibrium starts its solve from, or a
                one-off carry. ``None`` is a cold start.
            context: The name of the caller, for error messages.

        Returns:
            The equilibrium population of the population.
        """
        self.assert_equilibrium_label(label, context=context)
        sub = equilibrium_on_observables(
            self.equilibria[label],
            observables,
            key=self.equilibrium_dist_key(label),
            fields=fields,
            warm_start=warm_start,
            context=context,
        )
        return sub.dists[self.equilibrium_dist_key(label)]

    def equilibrium_at_cells(
        self,
        label: str,
        observables: Mapping[str, torch.Tensor],
        cells: CellSet,
        *,
        like: Fields | None = None,
        region: str | None = BULK,
        seed: str | None = None,
        windowed: bool = False,
        given: Collection[str] = (),
        key: Hashable | None = None,
        context: str,
    ) -> torch.Tensor:
        """
        Return the equilibrium of a population on some cells alone.

        The call goes to
        :meth:`~neurde.equilibrium_closures.base_equilibrium.BaseEquilibrium.at_cells`,
        which describes the warm start and the windowing.

        Args:
            label: The label of the population.
            observables: The macroscopic fields, by name.
            cells: The cells to evaluate on.
            like: The carrier that the observables were read from. ``None`` when the
                numbers are ones that the step just made.
            region: The warm-start region that only these cells update. ``None`` is a
                cold start that is not kept.
            seed: The region whose warm start a *region* that held nothing starts from.
            windowed: Whether an equilibrium that is not cell-local runs on the block of
                the grid that the cells form, and not on the whole grid.
            given: The observables that the caller holds at the values that *key*
                describes.
            key: The description of the *given* values. A caller that holds them fixed
                gets the equilibrium that it asked for before.
            context: The name of the caller, for error messages.

        Returns:
            The equilibrium, shape ``(B, C, n)``. ``C`` is ``Q``, or ``2 Q`` for a
            vector population. ``n`` is the number of cells.
        """
        self.assert_equilibrium_label(label, context=context)
        return self.equilibria[label].at_cells(
            observables,
            cells,
            like=like,
            region=region,
            seed=seed,
            windowed=windowed,
            given=given,
            key=key,
            context=context,
        )

    @override
    def refresh_spatial(self, *, moved: bool) -> None:
        """Refresh physics and family state after the run half settles the grid."""
        self._require_physics_lattice()
        self.physics.update_spatial_variables(self.context.grid)
        if moved:
            self._update_transport_spatial_variables()
        self.convection.refresh(self.context.grid, self.context.numeric)

    def _update_transport_spatial_variables(self) -> None:
        """Rebuild what advection derives from the rank-local grid."""

    # -------------------------------------------------------------------------------- #
    #                                    RECORDING                                     #
    # -------------------------------------------------------------------------------- #

    def recorded(self, fields: Fields) -> Fields:
        """
        Return *fields* as the recorder takes them.

        A porous medium's state is recorded in the superficial variables that a case states
        it in.

        Args:
            fields: The carrier.

        Returns:
            The carrier to record.
        """
        if self.porous is None:
            return fields
        stated = self.stated_observables(fields.observables)
        mass = self.physics.populations.mass_observable
        return fields.replace(
            observables={mass: stated[mass], "velocity": stated["velocity"]}
        )

    @override
    def record_step(
        self,
        recorder: ResultRecorder,
        accepted_step: int,
        fields: Fields,
        pred_length: int,
    ) -> None:
        self.record_level(recorder, accepted_step, fields, pred_length)
        if self.refinement is not None:
            self.refinement.record_step(accepted_step, pred_length)

    def record_level(
        self,
        recorder: ResultRecorder,
        accepted_step: int,
        fields: Fields,
        pred_length: int,
    ) -> None:
        """
        Record the state of this level at an accepted step.

        This is the part of :meth:`record_step` that is not the patch's.

        Args:
            recorder: The result recorder of the rollout.
            accepted_step: The accepted step to record.
            fields: The carrier after the step.
            pred_length: The time slots that the loop writes into.
        """
        super().record_step(recorder, accepted_step, fields, pred_length)

    @override
    def recording_payload(
        self, fields: Fields, *, forecast: bool = False
    ) -> RecordingPayload:
        """
        Take the snapshot of the carrier in the variables that a case states.

        Args:
            fields: The carrier after an accepted step.
            forecast: Whether the snapshot is a step of the forecast that the rollout
                keeps in memory. A file records fewer variables than that forecast.

        Returns:
            The snapshot, with a porous medium in its superficial variables.
        """
        return self.recorded(fields).for_recording(forecast=forecast)

    def rollout_snapshot_observable_keys(self, fields: Fields) -> list[str]:
        """
        Return the observables that the rollout watches for non-finite values.

        Args:
            fields: The carrier of the rollout. This method ignores it.

        Returns:
            The observables that the physics is built on.
        """
        return self.context.core_observables

    # -------------------------------------------------------------------------------- #
    #                             UNITS AND TIME CHANNELS                              #
    # -------------------------------------------------------------------------------- #

    @override
    def enter_solver_units(self) -> None:
        """Move solver carries into lattice units, then reference offsets."""
        self.convection.enter_lattice_frame(self.context.units, self.logger)
        self.convection.refresh(self.context.grid, self.context.numeric)
        check_reference_offsets(self.physics)
        if self.forcing_term is not None:
            self.forcing_term.enter_lattice_frame(self.context.units)
        if self.refinement is not None:
            self.refinement.enter_solver_units()

    @override
    def leave_solver_units(self) -> None:
        if self.refinement is not None:
            self.refinement.leave_solver_units()
        self.convection.restore_physical()
        if self.forcing_term is not None:
            self.forcing_term.restore_physical_carries()

    @override
    def declare_run_variables(
        self,
        *,
        runtime_logging: RuntimeLoggingConfig,
        io: IOConfig,
        plots: PlotsConfig,
    ) -> None:
        """
        Declare the cell map of each producing component, when the run keeps them.

        The method reads the policy of the run as configured, whatever a rollout later
        suppresses.

        Args:
            runtime_logging: The runtime logging config.
            io: The IO config.
            plots: The plots config.
        """
        policy = resolve_cell_maps_policy(
            runtime_log_cfg=runtime_logging,
            io_cfg=io,
            plots_cfg=plots,
            suppress_rollout_logs=False,
        )
        producers = cell_map_producers(self) if policy.store else []
        if producers:
            self.context.declare(
                tuple(p.cell_map_variable(record=policy.record) for p in producers)
            )

    @property
    @override
    def convection_time_ref(self) -> float | torch.Tensor | None:
        return self.convection.convection_time_ref

    @override
    def reads_step(self) -> bool:
        return self.forcing_term is not None and self.forcing_term.reads_step()

    @override
    def derive_time_channels(self, fields: Fields) -> None:
        """
        Derive ``time_convection``, the clock in domain crossings.

        The channel exists where the physics has a convective reference.
        """
        cref = self.convection_time_ref
        if cref is not None:
            fields.observables["time_convection"] = fields.observables["time"] / cref

    # -------------------------------------------------------------------------------- #
    #                                 COMPONENT STATE                                  #
    # -------------------------------------------------------------------------------- #

    @override
    def stateful_components(self) -> dict[str, ComponentState]:
        found = super().stateful_components()
        if self.refinement is not None:
            found.update(self.refinement.states())
        return found

    @override
    def statistics_owners(self) -> dict[str, StatisticsOwner]:
        found = super().statistics_owners()
        if self.refinement is not None:
            found.update(self.refinement.statistics_owners())
        return found

    # -------------------------------------------------------------------------------- #
    #                                    ACCESSORS                                     #
    # -------------------------------------------------------------------------------- #

    @property
    def dist_labels(self) -> tuple[str, ...]:
        """The keys of the advected populations in ``fields.dists``."""
        return self.physics.populations.labels

    @property
    def field_catalog(self) -> VariableCatalog:  # ty: ignore[incompatible-property-override]
        """
        The variables of the run, from the sealed variables of the context.

        They are not handed out before they are sealed, so a copy cannot miss what a
        later model declares.
        """
        return self.context.variables.catalog

    def to_pore_variables(self, fields: Fields) -> None:
        """
        Put the state of a case into the pore variables that the step carries.

        The conversion is in place, in the solver's units. A seed reads the observables that
        the equilibria are built from. A case states its state in the superficial variables
        of a porous medium, and the step carries the pore variables
        (:meth:`~neurde.porous.physics.PorousPhysics.pore_variables`). A clear fluid has none
        to convert.

        Args:
            fields: The carrier to convert.
        """
        porous = self.porous
        if porous is None:
            return
        observables = fields.observables
        mass = self.physics.populations.mass_observable
        observables[mass], observables["velocity"] = porous.pore_variables(
            observables[mass], observables["velocity"], observables["porosity"]
        )
