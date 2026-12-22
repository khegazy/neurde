# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The lattice-Boltzmann solver: collide, stream, apply boundaries, project.

The file holds ``LBMSolver``, registered as ``@register_solver("lbm")`` so that a case's
``solver:`` block can name it. It owns the LBM-specific numerical objects: the collision
operator, the streaming operator, the domain-face boundaries and the immersed obstacles.
It wires them to the physical ``physics``.

The file is the solver of the LBM family. The finite-volume family has its own in
``neurde.solver.finite_volume``, and ``neurde.solver.base`` holds what both share. The collide step,
the forcing, the stream, the subgrid closures, the refinement and the obstacles are in
their own modules, which this file imports.

Per-step ordering:

- ``collide``: delegates the collision to the physics.
- ``advect``: fills the ghost cells of the walls, streams (``self.transport``), then lets
  the physics correct the stream.
- The shared step template then calls ``_single_step_domain_faces`` for the domain-face
  boundary conditions and ``_single_step_post_stream`` for the obstacles. Both are eager.
  A case without any stays in the compiled step.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from typing import TYPE_CHECKING, Any, ClassVar, override

import torch

from neurde.calculators.stencil import LatticeStencil, SpatialDerivativeHost
from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.common.base_collision import CollisionConfigBase
from neurde.config.collisions.learned.corbetta import CorbettaCollision
from neurde.config.collisions.mrt.mrt import MRTCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.learned_collision import learned_collision_name
from neurde.config.components.solver import LBMSolverConfig
from neurde.config.components.subgrid import (
    EddyConfig,
    EffectiveViscosityConfig,
    ShockConfig,
    require_isothermal_population,
)
from neurde.config.plain import to_plain_value
from neurde.context.context import NeurdeContext
from neurde.equilibrium_closures.numeric.polynomial import Polynomial
from neurde.fields import Fields, FieldValue, PartitionView
from neurde.fields.variables.catalog import VariableCatalog
from neurde.fields.variables.names import (
    viscous_time_variable,
)
from neurde.fields.variables.populations import (
    COMPONENT_SUFFIXES,
    DIST_FAMILY_SUFFIXES,
    component_labels,
)
from neurde.fields.variables.reads import ReadsVariables
from neurde.fields.variables.spec import VariableSpec, mesoscopic, population
from neurde.forcing.variables import (
    forcing_variables,
)
from neurde.grid.patch import Patch
from neurde.ibm.recording import immersed_geometry
from neurde.io.rollout.geometry_metadata import assemble_recording_geometry
from neurde.kinetic.moments import summed_moments
from neurde.kinetic.populations import SolverFamily
from neurde.logging import NeurdeProcessLog
from neurde.obstacles.case_obstacles import CaseObstacles
from neurde.physics_schemes.base.pressure import PressureConvention
from neurde.physics_schemes.common.capabilities import (
    ShiftedPopulations,
    StencilReader,
    StreamCorrection,
)
from neurde.physics_schemes.common.multipole import (
    MultipoleSourceTarget,
    has_multipole_sources,
)
from neurde.porous.physics import LBMPorousPhysics
from neurde.runtime.distributed.halo import exchange_halo
from neurde.runtime.distributed.process import ProcessConfig
from neurde.simulation.clock import latest, start_clock
from neurde.simulation.metrics import format_metric_value
from neurde.solver.base import KineticSolver
from neurde.solver.base.compile_layout import CompileLayout
from neurde.solver.base.learned import LearnedComponent
from neurde.solver.base.refinement.fine_run import refined_run, uses_lattice_units
from neurde.solver.lbm.amr.hierarchy import LbmHierarchy
from neurde.solver.lbm.boundaries import BoundaryWrapper, build_domain_boundaries
from neurde.solver.lbm.boundaries.domain import (
    ConvectiveOutflow,
    Inlet,
    Neuman,
    PressureOutlet,
    Wall,
)
from neurde.solver.lbm.boundaries.domain_face import face_overlays
from neurde.solver.lbm.checkpoints import LBMCheckpoints
from neurde.solver.lbm.collide_step import CollideStep
from neurde.solver.lbm.collisions import get_collision, get_stabilizer
from neurde.solver.lbm.collisions.bgk.bgk import BGK
from neurde.solver.lbm.collisions.common.numeric_bgk import NumericBGK
from neurde.solver.lbm.collisions.learned.collision import LearnedCollision
from neurde.solver.lbm.collisions.mrt.mrt import MRT
from neurde.solver.lbm.compile_layout import iterative_equilibrium_on_solver
from neurde.solver.lbm.forcing.build import (
    build_forcing_term,
    refresh_forcing_buffers,
)
from neurde.solver.lbm.forcing.population_source import (
    write_sources,
)
from neurde.solver.lbm.forcing.step import (
    finish_forced_step,
    prepare_forced_forward,
    recenter_driven_forcing,
)
from neurde.solver.lbm.obstacles import LBMObstacles
from neurde.solver.lbm.physics.base import LBMPhysics
from neurde.solver.lbm.stream import get_stream
from neurde.solver.lbm.subgrid.closures import SubgridClosures
from neurde.solver.lbm.subgrid.eddy import get_eddy_closure
from neurde.solver.lbm.subgrid.effective_viscosity import (
    ClosureContext,
    EffectiveViscosity,
    get_effective_viscosity,
)
from neurde.solver.lbm.subgrid.shock import ShockViscosity
from neurde.solver.registry import register_solver
from neurde.units.validation import check_bgk_stability
from neurde.utils.differences import Partials
from neurde.utils.nvtx import nvtx_range

if TYPE_CHECKING:
    from neurde.config.components.refinement import PatchConfig
    from neurde.config.run_models import SolverRunConfig
    from neurde.forcing import ForcingLaw
    from neurde.io.rollout.geometry_metadata import RecordingGeometry
    from neurde.physics_schemes.base.physics import BasePhysics
    from neurde.simulation.protocols import StatisticsOwner
    from neurde.simulation.rollout_control import RolloutControl
    from neurde.solver.base import BaseSolver
    from neurde.solver.base.protocols import ComponentState
    from neurde.solver.lbm.boundaries.walls.manager import BoundaryOverlay
    from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
    from neurde.solver.lbm.collisions.common.base_stabilizer import BaseStabilizer
    from neurde.solver.lbm.stream.fixed.standard import StandardStream
    from neurde.solver.lbm.subgrid.eddy.base_eddy_closure import BaseEddyClosure
    from neurde.units.scale_report import ScaleReport
    from neurde.units.validation import CheckResult


@register_solver("lbm")
class LBMSolver(KineticSolver, SpatialDerivativeHost):
    """
    The lattice Boltzmann solver: collision, lattice-shift streaming and boundaries.

    The solver takes the case's blocks and the task's closures and stabilizer from the run.

    Args:
        run_cfg: The composed run config.
        context: The finished context of the run.
        process_config: The rank, device and launch metadata of this process.
        obstacles: The obstacles of the case.
        logger: The process log of the run.
        site: Where learned components keep their checkpoints. The default keeps none.

    Raises:
        TypeError: If ``case.solver`` is not a :class:`LBMSolverConfig`.
        ValueError: If the run states no equilibrium closure.
    """

    solver_family: ClassVar[SolverFamily] = "lbm"
    settles_scales: ClassVar[bool] = True
    lattice_config: LatticeConfig
    boundary_conditions: BoundaryWrapper | None
    obstacles: LBMObstacles  # ty: ignore[incompatible-mutable-override]
    physics: LBMPhysics[Any]  # ty: ignore[incompatible-mutable-override]
    bulk_mask: torch.Tensor | None
    collision: BaseCollision[Any] | None
    learned_collisions: torch.nn.ModuleDict
    """The learned collisions that replace the case's for their population, by label."""
    subgrid: SubgridClosures
    """The optional closures of the relaxation time (``case.subgrid``)."""
    transport: StandardStream
    stencil: LatticeStencil
    """The lattice stencil of the grid, over the axes that the stream wraps."""
    checkpoints: LBMCheckpoints
    forcing_term: ForcingLaw[Any] | None
    forcing_application: str
    seed_unwritten: bool
    collided_hook: Callable[[PartitionView], None] | None = None
    """Told the populations after the collision and before they move, and free to change
    them: what an adaptive mesh refinement hierarchy overwrites a patch's ghost cells with
    (``F_collided`` of each population), eager like the halo exchange it sits beside."""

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
        case = run_cfg.case
        transport_config = case.solver
        if not isinstance(transport_config, LBMSolverConfig):
            raise TypeError(
                f"case {case.id!r} has solver.type={transport_config.type!r}, "
                "and LBMSolver builds from solver.type='lbm'"
            )
        closure_configs = run_cfg.equilibrium_closures
        if closure_configs is None:
            raise ValueError(
                f"case {case.id!r} states no equilibrium closure: LBMSolver needs one "
                "for each population (case.equilibrium_closure)"
            )
        learned_collision_configs = run_cfg.learned_collisions
        # A learned collision relaxes the populations it names beside the case's
        # collision, which relaxes the others; every other run relaxes by its own block.
        collision_config = (
            case.collision
            if learned_collision_configs is not None
            else run_cfg.collision
        )
        self.forcing_application = "guo"
        self.forcing_term = None
        self.seed_unwritten = False
        super().__init__(
            run_cfg,
            context=context,
            process_config=process_config,
            obstacles=obstacles,
            logger=logger,
            site=site,
        )

        self.boundary_conditions = build_domain_boundaries(
            case.boundary_conditions,
            n_spatial_dims=context.grid.D,
            numeric=context.numeric,
        )

        if (
            context.grid.porous_medium is not None
            and self.boundary_conditions is not None
        ):
            unformed = sorted(
                {
                    type(condition).__name__
                    for condition in self.boundary_conditions.conditions
                    if not condition.holds_in_a_medium
                }
            )
            if unformed:
                raise ValueError(
                    f"case.porous_medium: {unformed} state a far field in the variables of a "
                    "clear fluid, and the cells of a medium hold the mass per bulk volume and "
                    "the pore velocity. The conditions that hold in a medium are the wall, "
                    "the Neumann, the convective outflow, the inlet and the pressure outlet."
                )

        self.obstacles = LBMObstacles(obstacles, self)

        self.equilibria = self.setup_equilibriums(closure_configs, site)
        self.rest_offset: dict[str, torch.Tensor] | None = None

        self.obstacles.build_walls()

        stabilizer = self.setup_stabilizer(collision_config, site.child("stabilizer"))
        effective_viscosity = self.setup_effective_viscosity(
            case.subgrid.effective, site.child("effective_viscosity")
        )
        self.collision = self.setup_collision(collision_config, stabilizer)
        self.learned_collisions = self.setup_learned_collisions(
            learned_collision_configs or {}, site
        )
        self.subgrid = SubgridClosures(
            effective=effective_viscosity,
            eddy=self.setup_eddy(case.subgrid.eddy),
            shock=self.setup_shock(case.subgrid.shock),
        )
        self.subgrid.declare_units(context)
        self.transport = self.setup_transport(transport_config=transport_config)

        self.refresh_spatial(moved=True)

        self.checkpoints = LBMCheckpoints(
            self,
            site=site,
            # What a resume reads back: the closures and stabilizer this
            # solver was built with.
            model_config={
                "equilibrium_closures": to_plain_value(closure_configs),
                "stabilizer": to_plain_value(collision_config),
                "collision": to_plain_value(learned_collision_configs),
                "effective_viscosity": to_plain_value(case.subgrid.effective),
            },
            lattice_config=case.lattice,
            weights=run_cfg.weights,
        )
        self.forcing_term = build_forcing_term(self, case.physics)
        if (
            self.forcing_term is not None
            and self.forcing_term.lbm_source_application == "multipole"
        ):
            self.forcing_application = "multipole"
        self.obstacles.build_immersed()
        if transport_config.shifted_populations:
            self.store_populations_shifted()

    @classmethod
    def solver_variables(
        cls, physics_cls: type[BasePhysics[Any]], components: int
    ) -> tuple[VariableSpec, ...]:
        """
        Declare the solver's scratch fields and the derived copies of every population.

        The bare population is the physics' own declaration, so it is skipped here. Only the
        equilibrium copy is recorded, because the rest are intermediates of one step and say
        nothing once that step has been accepted. A vector population streams one component
        at a time, and the restack holds each as a scalar population. The collided copy
        is the one that the forecast of a rollout records and a file does not: a loss that
        scores the collision of a step reads it.

        The ``momentum_time_scale`` is the solver's too. The solver writes it, after the
        mass population relaxes, as the time scale that the collision applied
        (:meth:`BaseCollision.collision_time_scale`), whatever the collision.

        Args:
            physics_cls: The physics class of the run.
            components: The number of components of a vector field of the run.

        Returns:
            The variable specifications.
        """
        specs: list[VariableSpec] = [
            mesoscopic("momentum_time_scale", owner="lbm", record=True)
        ]
        for declared in physics_cls.populations.populations:
            label, count = declared.label, declared.components_in(components)
            specs.append(viscous_time_variable(label, owner="lbm"))
            for suffix in DIST_FAMILY_SUFFIXES:
                if not suffix or (suffix == "eq" and label.endswith("eq")):
                    continue
                specs.append(
                    population(
                        f"{label}{suffix}",
                        owner="lbm",
                        components=count,
                        record=suffix == "eq",
                        forecast=suffix == "_collided",
                    )
                )
            for part in component_labels(label, count):
                for suffix in COMPONENT_SUFFIXES:
                    specs.append(
                        population(f"{part}{suffix}", owner="lbm", record=False)
                    )
        return tuple(specs)

    @override
    def declare_units(self) -> None:
        """Add this solver's units: the physics' variables, then the forcing's."""
        super().declare_units()
        ctx = self.context
        D = ctx.grid.D
        ctx.declare(
            (
                *type(self).solver_variables(ctx.physics_cls, ctx.grid.components),
                *forcing_variables(D),
            )
        )

    # -------------------------------------------------------------------------------- #
    #                                     THE STEP                                     #
    # -------------------------------------------------------------------------------- #

    @override
    def single_step_collide_advect(self, fields: Fields) -> Fields:
        if (manager := self.obstacles.immersed) is not None:
            manager.before_collide(self, fields)
            fields = self.compute_equilibrium_populations(fields)
        return super().single_step_collide_advect(fields)

    def collide(self, fields: Fields) -> Fields:
        """
        Collide every population of *fields* through the collide of the physics.

        The method drops the collided populations of the last step first. It then checks
        that the physics relaxed every population and delivered the sources.

        Args:
            fields: The carrier of the step.

        Returns:
            *fields*, with the collided populations.
        """
        for lbl in self.dist_labels:
            old = fields.dists.pop(f"{lbl}_collided", None)
            del old

        self._require_physics_lattice()
        step = CollideStep(self, fields)
        self.physics.collide(fields, step)
        step.require_complete()
        self.dd_debug.stage("after_collide")
        return fields

    def advect(self, fields: Fields) -> Fields:
        """
        Stream the collided populations of *fields*.

        The physics corrects the stream afterwards, when it has a correction.

        Args:
            fields: The carrier of the step.

        Returns:
            *fields*, with the streamed populations.
        """
        fields = self.transport(fields)
        if self.rest_offset is not None:
            for label, offset in self.rest_offset.items():
                fields.dists[label] = fields.dists[label] + offset
        physics = self.physics
        if isinstance(physics, StreamCorrection):
            physics.after_stream(fields)
        self.dd_debug.stage("after_stream")
        return fields

    @override
    def _single_step_post_advect(self, fields: Fields) -> Fields:
        if self.forcing_term is None:
            return super()._single_step_post_advect(fields)
        with nvtx_range("finish_forced_step"):
            fields = finish_forced_step(self, fields)
        self.dd_debug.stage("after_equilibrium")
        return fields

    def _single_step_domain_faces(self, fields: Fields) -> Fields:
        """
        Apply the domain-face BCs, including the absorbing sponge.

        The BCs run eager. A case without any stays in the compiled step.

        Args:
            fields: The carrier after the stream.

        Returns:
            *fields*, after the domain-face BCs.
        """
        if self.boundary_conditions is None:
            return fields
        return self._apply_domain_faces(fields)

    @torch.compiler.disable
    def _apply_domain_faces(self, fields: Fields) -> Fields:
        """The face BCs, eager: they use ``equilibria``."""
        assert self.boundary_conditions is not None
        self.compute_observables(fields)
        fields = self.boundary_conditions(self, fields)
        self.dd_debug.stage("after_boundary_conditions")
        return fields

    @override
    def _single_step_post_stream(self, fields: Fields) -> Fields:
        """
        Apply the link-wall obstacles and the continuum IBM fills after the stream.

        They run eager. A case without obstacles stays in the compiled step.

        Args:
            fields: The carrier after the stream.

        Returns:
            *fields*, after the obstacle conditions.
        """
        if self.obstacles.walls is None and self.obstacles.immersed is None:
            return fields
        return self._apply_obstacles(fields)

    @torch.compiler.disable
    def _apply_obstacles(self, fields: Fields) -> Fields:
        """The obstacle conditions after stream, eager."""
        if (walls := self.obstacles.walls) is not None:
            self.compute_observables(fields)
            fields = walls.apply_post_stream(self, fields)
            self.dd_debug.stage("after_obstacles")
        manager = self.obstacles.immersed
        return fields if manager is None else manager.after_stream(self, fields)

    @override
    def _single_step_comm(
        self,
        dists: PartitionView,
        mesoscopic: PartitionView,
    ) -> tuple[PartitionView, PartitionView]:
        if self.context.layout.enabled or self.collided_hook is not None:
            self._exchange_collided(dists)
        return dists, mesoscopic

    @torch.compiler.disable
    def _exchange_collided(self, dists: PartitionView) -> None:
        """
        Halo-exchange the collided populations and hand them to the hook.

        This runs eager. A run on one rank with no hook stays in the compiled step.
        """
        domain = self.context.layout
        if domain.enabled:
            for lbl in self.dist_labels:
                lbl_collided = f"{lbl}_collided"
                src = dists.pop(lbl_collided)
                dists[lbl_collided] = exchange_halo(src, domain)
                del src
        if self.collided_hook is not None:
            self.collided_hook(dists)

    @override
    def compile_core(self) -> CompileLayout:
        """
        Compile the whole ``step``, or only the collide/advect split.

        The split is for an iterative equilibrium.

        An iterative equilibrium (Levermore) stays eager around the split. The obstacle
        conditions run eagerly (``_apply_obstacles``, outside the collide/advect region).
        The compiled kernel shadows the method on the instance and the eager one is kept
        beside it. Compiling twice therefore compiles the eager one again, and not the
        compiled one. A compiled function guards on the leaves of its carrier and their
        order, and the first steps of a run write leaves and move others. The kernel
        therefore runs eagerly until an accepted step has returned the layout of its
        carrier unchanged (``settled_layouts``). The consistent seed never does, so it
        stays eager.

        Returns:
            The layout that says which methods the method compiled.
        """
        iterative = iterative_equilibrium_on_solver(self)
        method, eager_name = (
            ("single_step_collide_advect", "single_step_collide_advect_eager")
            if iterative
            else ("step", "_step_eager")
        )
        eager = self.__dict__.get(eager_name, getattr(self, method))
        setattr(self, eager_name, eager)  # noqa: B010
        compiled = torch.compile(eager)

        def step(fields: Fields, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            settled = fields.signature in self.settled_layouts
            return (compiled if settled else eager)(fields, *args, **kwargs)

        setattr(self, method, step)  # noqa: B010
        return CompileLayout(
            arm="iterative_equilibrium" if iterative else "full_step",
            compiled=[method],
        )

    def compute_equilibrium_populations(self, fields: Fields) -> Fields:
        """
        Compute the equilibrium of every population of *fields*.

        Args:
            fields: The carrier whose observables the equilibria read.

        Returns:
            *fields*, with the equilibria.

        Raises:
            RuntimeError: If the solver has no equilibria.
        """
        if not self.equilibria:
            raise RuntimeError(
                "LBMSolver requires equilibrium models (equilibria); "
                "check the closures of the run"
            )
        for lbl in self.dist_labels:
            old = fields.dists.pop(f"{lbl}eq", None)
            del old
            self.equilibria[lbl](fields)
        self.physics.after_equilibria(fields)
        if isinstance(self.porous, LBMPorousPhysics):
            self.porous.hold_rest(fields)
        return fields

    def populations_equilibrium(self, fields: Fields) -> torch.Tensor | None:
        """
        Return the equilibrium of ``F``'s own moments, if the held one shifted.

        A source can shift it. A porous medium has a force of its own, the force of the walls
        of its pores. A forcing law shifts
        the observables that build the equilibrium by the half steps of its sources (``rho =
        sum f + q/2``, ``u = (sum f c + F/2) / sum f``). The collision then delivers
        them exactly. ``Feq - F`` then carries ``q/2`` and ``F/2``.

        A collision can measure the departure from equilibrium
        (:attr:`~neurde.solver.lbm.collisions.common.base_collision.BaseCollision.reads_state_equilibrium`)
        or hand it to a stabilizer. It then asks for the equilibrium of ``sum f`` and
        ``sum f c / sum f``. What it measures is then the flow's departure from equilibrium
        and not the size of the source.

        Args:
            fields: The carrier of the step.

        Returns:
            The equilibrium. None when nothing has shifted it, because ``Feq`` is then that
            equilibrium.
        """
        physics = self.physics
        multipole_idle = self.forcing_application == "multipole" and not (
            isinstance(physics, MultipoleSourceTarget) and has_multipole_sources(fields)
        )
        if (self.forcing_term is None or multipole_idle) and self.porous is None:
            return None
        observables = fields.observables
        mass = self.physics.populations.mass_observable
        bare = physics.get_observables(physics.moments(fields.dists))
        return self.equilibrium_at_observables(
            self.physics.populations.mass_label,
            {**observables, mass: bare[mass], "velocity": bare["velocity"]},
            fields=fields,
            context="the stabilizer's equilibrium",
        )

    # -------------------------------------------------------------------------------- #
    #                            INITIAL STATE AND ROLLOUT                             #
    # -------------------------------------------------------------------------------- #

    @override
    def begin_rollout(self, fields: Fields, control: RolloutControl) -> None:
        """
        Prepare a forced run's law for the carrier it starts from.

        The first carrier is where the masks of the obstacles land on the grid. The solver
        built them at setup, before any carrier existed.

        Args:
            fields: The first carrier.
            control: The control of the rollout.
        """
        if self.forcing_term is not None:
            prepare_forced_forward(
                self, fields, resume_simulation=control.resume_simulation
            )
        self.sync_bulk_mask_from_boundaries(fields)
        self.ensure_rest_offset(fields)

    @override
    def prepare_initial_state(
        self,
        fields: Fields,
        *,
        resume: bool,
        population_corrector: Callable[..., Any] | None = None,
    ) -> Fields:
        """
        Prepare the initial state: the seed, the source half step, the observables.

        The order is as follows. The seed. Then the half step of the sources written into its
        populations (:func:`~neurde.solver.lbm.forcing.population_source.write_sources`).
        Then the initial observables and the equilibria
        (:meth:`~neurde.solver.base.kinetic_solver.KineticSolver.prepare_initial_state`).
        Under a forcing law, the observables are read again with the law's half step at the
        clock the start is at.

        A resume, and a replay of a recorded rollout (populations that were never seeded
        here), hold the half step already.

        Args:
            fields: The initial carrier.
            resume: Whether the run resumes a checkpoint.
            population_corrector: A function that corrects the seeded populations. None
                means no correction.

        Returns:
            The carrier with its populations, observables and equilibria.
        """
        self.ensure_rest_offset(fields)
        if resume:
            return fields
        if self.is_observable_only_ic(fields, resume):
            fields = self.seed_populations_from_observables(
                fields, population_corrector=population_corrector
            )
        if self.seed_unwritten:
            self.seed_unwritten = False
            write_sources(self, fields)
        fields = super().prepare_initial_state(
            fields, resume=resume, population_corrector=population_corrector
        )
        if self.forcing_term is None:
            return fields
        return finish_forced_step(
            self, fields, step=fields.observables.get("time_index", 0)
        )

    @override
    def after_seed(self, fields: Fields, *, settled: bool = False) -> None:
        """
        Leave the populations as the observables state them.

        The method marks the sources as unwritten.

        The solver writes the half step of the sources at the start of the rollout
        (``seed_unwritten``). It waits until the clock and what drives the sources are
        at their first values.

        Args:
            fields: The seeded carrier. The method ignores it.
            settled: Whether the populations come from the consistent initialization. The
                method ignores it: the half step of the sources is written either way.
        """
        del fields, settled
        self.seed_unwritten = True

    @override
    def needs_rollout_initial_observables(self) -> bool:
        return True

    @override
    def ensure_rollout_time_observables(self, fields: Fields) -> None:
        """
        Start the clock at rollout entry, stepping by the temporal resolution.

        The step is the resolution in lattice units, which is exactly ``1.0`` whenever the
        time scale is the resolution. ``time`` is then the step count, as lattice
        Boltzmann has always assumed. It stays physical time if the two are ever decoupled.

        Args:
            fields: The carrier at rollout entry.
        """
        dt = self.context.time.fixed_dt
        start_clock(
            fields.observables,
            index=self._resolve_rollout_t0_index(fields.observables, dt=dt),
            dt=dt,
            dtype=self.numeric.dtype,
            device=self.numeric.device,
        )
        self.derive_time_channels(fields)

    # -------------------------------------------------------------------------------- #
    #                                    REST STATE                                    #
    # -------------------------------------------------------------------------------- #

    def ensure_rest_offset(self, fields: Fields) -> None:
        """
        Build the offset of the medium at rest, once for the grid.

        A start builds it before its first step, whether a rollout or a seed asks, so that
        every step the solver takes has it. A new grid drops it.

        Args:
            fields: The carrier that the start is made from.
        """
        if self.porous is not None and self.rest_offset is None:
            self.rest_offset = self.build_rest_offset(fields)

    def build_rest_offset(self, fields: Fields) -> dict[str, torch.Tensor]:
        """
        Build the populations that hold the medium at rest through the stream.

        The populations carry the mass per bulk volume. A medium at rest has the mass
        ``eps rho_0``, which varies in space, and the stream moves the populations of that
        state: it does not leave them where they are. The momentum that the stream gives
        them is ``-theta grad(M)``, which the force of the walls of the pores
        (:meth:`~neurde.porous.physics.LBMPorousPhysics.wall_force`) is to cancel. A force is
        streamed with the populations and the cancelling is then not exact, so that a fluid
        at rest drifts where the porosity changes.

        The offset is what the stream leaves out of the medium at rest, ``f_rest -
        stream(f_rest)``, for each population. It is a constant of the grid.
        :meth:`advect` adds it to the stream. The stream then moves only the departure from the rest state, and the
        force of the walls is the one of that departure.

        Args:
            fields: The carrier that the rollout starts from. It gives the rest state of
                the physics.

        Returns:
            The offset of each population, shape ``(1, Q, *spatial)``.
        """
        porous = self.porous
        assert isinstance(porous, LBMPorousPhysics), (
            "the lattice step builds the porous variant of its capability"
        )
        medium = self.context.grid.porous_medium
        assert medium is not None, "a porous variant has a medium"
        mass = self.physics.populations.mass_observable
        mass_at_rest = medium.porosity * porous.rest_density()
        rest_fields = self.make_fields(
            observables={
                mass: mass_at_rest,
                "velocity": torch.zeros_like(mass_at_rest).expand(
                    1, self.context.grid.components, *mass_at_rest.shape[2:]
                ),
                "temperature": torch.zeros_like(mass_at_rest)
                + porous.rest_temperature(),
            },
            units="lattice",
        )
        for label in self.dist_labels:
            self.equilibria[label](rest_fields)
        porous.bind_rest(rest_fields)
        at_rest = {}
        for label in self.dist_labels:
            at_rest[label] = rest_fields.dists.pop(f"{label}eq")
            rest_fields.dists[f"{label}_collided"] = at_rest[label]
        streamed = self.transport(rest_fields).dists
        return {label: at_rest[label] - streamed[label] for label in self.dist_labels}

    def rest_observables(self, fields: Fields) -> dict[str, torch.Tensor]:
        """
        Return the quiescent state an absorbing buffer relaxes toward, cell by cell.

        The state holds the physics' mass observable, the ``velocity``, the
        ``temperature`` and the field of each vector population. The mass observable is
        the ``density`` of a gas or the ``height`` of a shallow layer. A vector
        population is a magnetic field. It is in the solver's frame, and each
        entry broadcasts over the grid. A physics whose rest state varies over the grid
        gives it (:meth:`~neurde.physics_schemes.base.physics.BasePhysics.rest_observables`).
        Otherwise it is the case's uniform one, authored in the case's units. It has the
        reference mass, the initial temperature, no flow and no field, as one-cell
        fields. The initial condition's mass replaces a missing reference mass. A
        missing initial temperature is the reference temperature of the physics (the
        ambient gas that ``ambient_observables`` paints), and the lattice's temperature
        replaces that when the physics has none.

        Args:
            fields: The carrier, which the physics can read to give its own rest state.

        Returns:
            The rest observables, by name.
        """
        supplied = self.physics.rest_observables(fields)
        if supplied is not None:
            return supplied
        populations = self.physics.populations
        mass = populations.mass_observable
        initial = self.context.initial_conditions
        mass0 = self.context.physics_parameters.case.tensor_by_name(mass)
        if mass0 is None:
            mass0 = initial.get(mass, 1.0)
        t0 = initial.get("temperature", None)
        if t0 is None:
            t0 = self.context.physics_parameters.case.tensor_by_name("temperature")
        if t0 is None:
            t0 = self.lattice.reference_temperature
        components = self.context.grid.components
        one_cell = (1,) * self.context.grid.D
        rest = {
            mass: self.scalar_to(mass, mass0).reshape(1, 1, *one_cell),
            "velocity": self.scalar_to("velocity", 0.0)
            .reshape(1, 1, *one_cell)
            .expand(1, components, *one_cell)
            .clone(),
            "temperature": self.scalar_to("temperature", t0).reshape(1, 1, *one_cell),
        }
        moment_of = summed_moments(populations.moments)
        for label in populations.vector_components(components):
            rest[moment_of[label]] = self.numeric.zeros((1, components, *one_cell))
        medium = self.context.grid.porous_medium
        if medium is not None:
            rest[mass] = rest[mass] * medium.porosity
        return rest

    # -------------------------------------------------------------------------------- #
    #                            SETUP (CALLED BY __init__)                            #
    # -------------------------------------------------------------------------------- #

    def setup_stabilizer(
        self,
        collision_config: CollisionConfigBase | None,
        site: CheckpointSite,
    ) -> BaseStabilizer[Any]:
        """
        Build the stabilizer of the collision.

        Args:
            collision_config: The collision block, whose ``(type, method)`` names the
                stabilizer. A block with no method, or None, builds ``NumericBGK``.
            site: Where a learned model keeps its checkpoints.

        Returns:
            The stabilizer.
        """
        return get_stabilizer(
            collision_config=collision_config,
            lattice_config=self.lattice_config,
            logger=self.logger,
            lattice=self.lattice,
            context=self.context,
            site=site,
        )

    def setup_collision(
        self,
        collision_config: CollisionConfigBase | None,
        stabilizer: BaseStabilizer[Any],
    ) -> BaseCollision[Any]:
        """
        Build the collision and bind the stabilizer to it.

        Args:
            collision_config: The collision. The method refuses None.
            stabilizer: The stabilizer to bind.

        Returns:
            The collision.

        Raises:
            ValueError: If *collision_config* is None, or if the collision does not relax
                a population of the physics.
        """
        if collision_config is None:
            raise ValueError(
                "LBMSolver requires a collision: set case.collision (config key "
                "`collision`), for example `collision: {type: bgk}`"
            )
        components = self.physics.populations.vector_components(
            self.context.grid.components
        )
        lattices = {
            label: self.lattice
            for declared in self.physics.populations.populations
            for label in (
                declared.label,
                *component_labels(declared.label, components.get(declared.label, 0)),
            )
        }
        if (
            isinstance(collision_config, MRTCollision)
            and collision_config.sigma is not None
        ):
            require_isothermal_population(
                "collision: sigma",
                physics=type(self.physics).__name__,
                supported=self.physics.subgrid_eddy_viscosity,
            )
        collision = get_collision(
            collision_config,
            context=self.context,
            logger=self.logger,
            lattices=lattices,
        )
        populations = self.physics.populations
        relaxed = populations.relaxed_by(collision.relaxes)
        for declared in populations.populations:
            if declared.label not in relaxed:
                kind = (
                    "a vector"
                    if declared.vector
                    else "a signed"
                    if declared.signed
                    else "an energy"
                )
                raise ValueError(
                    f"{type(self.physics).__name__}'s {declared.label} is {kind} "
                    f"population, which the {type(collision).__name__} collision "
                    f"does not relax: it relaxes only the {collision.relaxes!r} "
                    "populations"
                )
        collision.bind_stabilizer(stabilizer)
        return collision

    def setup_learned_collisions(
        self,
        configs: Mapping[str, CorbettaCollision],
        site: CheckpointSite,
    ) -> torch.nn.ModuleDict:
        """
        Build the learned collisions of the populations that the model replaces.

        Args:
            configs: The learned collision configuration of each population, by label.
            site: Where the learned collisions keep their checkpoints.

        Returns:
            The learned collisions, by label.

        Raises:
            ValueError: If a label is not an unsigned scalar population of the physics.
        """
        populations = self.physics.populations
        unsigned = populations.relaxed_by("unsigned")
        collisions = torch.nn.ModuleDict()
        for label, config in configs.items():
            if label not in unsigned:
                raise ValueError(
                    f"a learned collision relaxes an unsigned scalar population of "
                    f"{type(self.physics).__name__} ({list(unsigned)}), not {label!r}"
                )
            collisions[label] = LearnedCollision(
                label,
                config,
                self.lattice_config,
                nodes=self.lattice.velocities,
                conserve_momentum=label == populations.mass_label,
                context=self.context,
                logger=self.logger,
                site=site.child(learned_collision_name(label)),
            )
        return collisions

    def setup_effective_viscosity(
        self,
        config: EffectiveViscosityConfig | None,
        site: CheckpointSite,
    ) -> EffectiveViscosity[Any] | None:
        """
        Build the effective viscosity of a homogenized medium.

        Args:
            config: The effective viscosity configuration. None builds none.
            site: Where a learned closure keeps its checkpoints.

        Returns:
            The closure, or None when *config* is None.

        Raises:
            ValueError: If the physics relaxes more than one population.
        """
        if config is None:
            return None
        if len(self.physics.populations.labels) > 1:
            raise ValueError(
                f"effective_viscosity: {config.type} scales the relaxation time of the "
                "one population a physics relaxes; the other populations of "
                f"{type(self.physics).__name__} would keep the physical one"
            )
        return get_effective_viscosity(
            config,
            ClosureContext(
                numeric=self.numeric,
                lattice_config=self.lattice_config,
                lattice=self.lattice,
                logger=self.logger,
                context=self.context,
                device=self.numeric.device,
                site=site,
            ),
        )

    def setup_eddy(self, eddy_config: EddyConfig | None) -> BaseEddyClosure | None:
        """
        Build the eddy closure.

        Args:
            eddy_config: The eddy closure configuration. None builds none.

        Returns:
            The closure, or None when *eddy_config* is None.
        """
        if eddy_config is None:
            return None
        physics = self.physics
        require_isothermal_population(
            f"eddy: {eddy_config.type}",
            physics=type(physics).__name__,
            supported=physics.subgrid_eddy_viscosity,
        )
        return get_eddy_closure(eddy_config, self.numeric, self.lattice)

    def setup_shock(self, shock_config: ShockConfig | None) -> ShockViscosity | None:
        """
        Build the shock viscosity.

        Args:
            shock_config: The shock viscosity configuration. None builds none.

        Returns:
            The closure, or None when *shock_config* is None.

        Raises:
            ValueError: If the physics does not record an absolute pressure.
        """
        if shock_config is None:
            return None
        physics = self.physics
        if physics.pressure_convention is not PressureConvention.ABSOLUTE:
            raise ValueError(
                f"shock viscosity ({shock_config.type}) takes ratios of the "
                f"pressure of a gas, and {type(physics).__name__} records "
                f"{physics.pressure_convention.value!r} pressure: use a physics with an "
                "absolute one (compressible_fluids, compressible_mhd)"
            )
        return ShockViscosity(
            shock_config,
            self.numeric,
            dimension=self.context.grid.D,
            mass_observable=physics.populations.mass_observable,
            pressure=physics.get_pressure,
        )

    def setup_transport(
        self, transport_config: LBMSolverConfig | None
    ) -> StandardStream:
        """
        Build the stream and give it the domain decomposition of the run.

        Args:
            transport_config: The stream settings. None builds the defaults.

        Returns:
            The stream.
        """
        physics = self.physics
        streaming = get_stream(
            stream_config=transport_config,
            lattice=self.lattice,
            dist_labels=self.dist_labels,
            tensor_dist_labels=physics.populations.vector_components(
                self.context.grid.components
            ),
            numeric=self.numeric,
        )
        streaming.domain_decomposition = self.context.layout
        return streaming

    @override
    def _update_transport_spatial_variables(self) -> None:
        layout = self.context.layout
        spatial_grid = list(layout.local_grid)
        transport = self.transport
        transport.domain_decomposition = layout
        physics = self.physics
        transport.link_geometry = (
            physics.link_geometry() if isinstance(physics, StreamCorrection) else None
        )
        transport.initialize_streaming(spatial_grid)
        self.rest_offset = None
        if self.boundary_conditions is not None:
            self.transport = self.boundary_conditions.spatial_update(
                spatial_grid, transport
            )
            self.boundary_conditions.refresh_from_solver(self)
        periodic_axes = self.transport.periodic_axes
        self.stencil = LatticeStencil(layout, self.lattice, periodic_axes)
        self.subgrid.require_domain(
            periodic_axes=periodic_axes,
            obstacles=self.obstacles.case,
            decomposed=layout.enabled,
        )
        if self.collision is not None:
            self.collision.bind_periodic_axes(periodic_axes)
            self.collision.require_domain(
                periodic_axes=periodic_axes,
                obstacles=self.obstacles.case,
                decomposed=layout.enabled,
            )
        physics.require_domain(
            periodic_axes=periodic_axes,
            obstacles=self.obstacles.case,
            decomposed=layout.enabled,
            conditions=(
                ()
                if self.boundary_conditions is None
                else self.boundary_conditions.conditions
            ),
        )
        if isinstance(physics, StencilReader):
            physics.bind_stencil(self.stencil)
        if isinstance(physics, StreamCorrection):
            physics.bind_stream(transport)
        refresh_forcing_buffers(self)

    @override
    def refresh_spatial(self, *, moved: bool) -> None:
        super().refresh_spatial(moved=moved)
        spatial_grid = list(self.context.layout.local_grid)
        self.bulk_mask = None
        if not (self.boundary_conditions or self.obstacles.case.link_walls):
            return
        walls = self.obstacles.walls
        if walls is not None and walls.fluid_mask is not None:
            self.bulk_mask = walls.fluid_mask.clone()
        else:
            self.bulk_mask = torch.ones(
                spatial_grid, device=self.numeric.device, dtype=torch.bool
            )
            for obstacle in self.obstacles.case.link_walls:
                self.bulk_mask[obstacle.mask] = False
        if self.boundary_conditions is not None:
            self.boundary_conditions.create_mask(spatial_grid)
            self.bulk_mask[self.boundary_conditions.mask] = False
        self.bulk_mask = torch.reshape(
            self.bulk_mask,
            [1] * 3 + list(spatial_grid),
        )

    def sync_bulk_mask_from_boundaries(self, fields: Fields) -> None:
        """
        Align the ``bulk_mask`` and the stream's fluid cells with the fluid mask.

        The compiled step reads the ``bulk_mask``. The fractional shift keeps its populations out of the solid. The method reads the
        mask off the carrier and not off the manager. The manager published it on the
        carrier, and anything else reads it from there: a training run's loss mask and the
        recorder.

        Args:
            fields: The carrier that holds the fluid mask.
        """
        manager = self.obstacles.walls
        bulk_mask = self.bulk_mask
        if manager is None or bulk_mask is None:
            return
        manager.publish(fields)
        fluid = fields.obstacles.get("fluid_mask")
        if fluid is None:
            return
        self.transport.confine(fluid)
        if bulk_mask.ndim == fluid.ndim + 3:
            self.bulk_mask = fluid.view(1, 1, 1, *fluid.shape).to(dtype=bulk_mask.dtype)
        elif bulk_mask.shape == fluid.shape:
            self.bulk_mask = fluid.clone()

    # -------------------------------------------------------------------------------- #
    #                              POPULATIONS AND FIELDS                              #
    # -------------------------------------------------------------------------------- #

    def store_populations_shifted(self) -> None:
        """
        Store the mass population as its departure from rest, ``f - w``.

        This is the low precision capability of
        :class:`~neurde.physics_schemes.common.capabilities.ShiftedPopulations`. A run in
        single precision or lower keeps the digits of a low Mach number flow with it.
        The method applies it where every component this run uses is written for it. The
        equilibrium is built shifted, the density sum gains the rest, and what a
        collision does to ``f - feq`` is the same. The method refuses what reads the
        absolute population, and does not run it on the wrong numbers. That includes an
        entropic collision's logarithm, a closure's density, a face that reconstructs
        from the populations and a learned model's features.

        Raises:
            ValueError: If the physics cannot store its populations shifted, or if a
                component of the run reads the absolute population.

        References:
            - [@Lehmann2022]: the shifted populations ``f - w`` in 32-bit and 16-bit
              number formats.
            - [@Skordos1993]: the population stored as its departure from the rest state.
        """
        physics = self.physics
        refusals: list[str] = []
        if not isinstance(physics, ShiftedPopulations):
            raise ValueError(
                f"{type(physics).__name__} cannot store its populations shifted "
                "(solver.shifted_populations)"
            )
        label = self.physics.populations.mass_label
        equilibrium = self.equilibria[label] if label in self.equilibria else None
        if not isinstance(equilibrium, Polynomial):
            refusals.append(
                f"the {label} equilibrium is not the polynomial one "
                f"({type(equilibrium).__name__})"
            )
        if self.lattice.is_shifted or not self.context.grid.link_frame.has_unit_links:
            refusals.append(
                "the lattice is shifted or its links vary from cell to cell"
            )
        collision = self.collision
        if not isinstance(collision, (BGK, MRT)):
            refusals.append(
                f"the {type(collision).__name__} collision reads the absolute population "
                "(the entropic one takes its logarithm, KBC divides by its equilibrium; "
                "BGK, MRT and the regularized collisions take what is left of it)"
            )
        stabilizer = None if collision is None else collision.stabilizer
        if stabilizer is not None and not isinstance(stabilizer, NumericBGK):
            refusals.append(
                f"the {type(stabilizer).__name__} stabilizer reads the population"
            )
        if (
            self.subgrid.effective is not None
            and self.subgrid.effective.learned is not None
        ):
            refusals.append("a learned effective viscosity reads the population")
        if self.subgrid.eddy is not None:
            refusals.append("the eddy closure reads the density from the population")
        if self.subgrid.shock is not None:
            refusals.append(
                "the shock viscosity reads the observables of the population"
            )
        if self.obstacles.case.continuum_ibm:
            refusals.append("a continuum immersed boundary reads the population")
        if any(
            (wall := obstacle.boundary_spec) is not None
            and getattr(wall, "reconstruction", "halfway") != "halfway"
            for obstacle in self.obstacles.case.link_walls
        ):
            refusals.append("a wall that reconstructs its populations (grad)")
        faces = (
            []
            if self.boundary_conditions is None
            else self.boundary_conditions.children
        )
        for condition in faces:
            if not isinstance(
                condition, (ConvectiveOutflow, Inlet, Neuman, PressureOutlet, Wall)
            ):
                refusals.append(f"the {type(condition).__name__} face")
        if refusals:
            raise ValueError(
                "solver.shifted_populations is not available here: "
                + "; ".join(refusals)
            )
        D = self.context.grid.D
        rest = self.numeric.tensor(self.lattice.static_weights).view(
            1, self.lattice.Q, *([1] * D)
        )
        physics.bind_population_rest(rest)
        assert isinstance(equilibrium, Polynomial)
        equilibrium.bind_population_rest(rest)
        if isinstance(collision, MRT):
            collision.bind_population_rest(label, rest)

    @override
    def whole_populations(self, dists: Mapping[str, Any]) -> dict[str, Any]:
        """
        Return populations with the rest added back to the mass one and its equilibrium.

        A low precision run that stores its mass population shifted
        (:class:`~neurde.physics_schemes.common.capabilities.ShiftedPopulations`,
        [@Lehmann2022]) holds ``f - f_rest``. A file and a forecast hold ``f``. The sum is in double
        precision. A run that stores whole populations returns them as they are.

        Args:
            dists: The populations by label, each ``[B, Q, ...]`` with the time axis, if
                any, after ``Q``.

        Returns:
            A new mapping. The shifted populations are in double precision.
        """
        physics = self.physics
        if not (
            isinstance(physics, ShiftedPopulations)
            and physics.population_rest is not None
        ):
            return dict(dists)
        rest = physics.population_rest.to(torch.float64)
        label = physics.populations.mass_label
        return {
            key: (
                value.to(torch.float64) + rest.reshape(1, -1, *([1] * (value.ndim - 2)))
                if key in (label, f"{label}eq") and isinstance(value, torch.Tensor)
                else value
            )
            for key, value in dists.items()
        }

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
        Make a carrier that already holds the masks and poses of the obstacles.

        The seed of the populations reads them (a wall's mirror image) before any step.

        Args:
            dists: The populations, by label.
            mesoscopic: The mesoscopic fields, by name.
            observables: The observables, by name.
            obstacles: The obstacle fields, by name.
            units: The unit system of the values.

        Returns:
            The carrier.
        """
        fields = super().make_fields(
            dists=dists,
            mesoscopic=mesoscopic,
            observables=observables,
            obstacles=obstacles,
            units=units,
        )
        if self.obstacles.walls is not None:
            self.obstacles.walls.publish(fields)
        return fields

    def cell_map_overlays(self) -> list[BoundaryOverlay] | None:
        """
        Return the boundary overlays to tint over the iteration-count heatmaps.

        Returns:
            The overlays of the wall manager, or ``None`` without link walls.
        """
        manager = self.obstacles.walls
        return None if manager is None else manager.cell_map_overlays()

    @override
    def fluid_mask(self) -> torch.Tensor | None:
        """
        Return the bulk mask: the fluid cells off the domain faces.

        When no bulk mask was built, the method returns the walls' own fluid mask.

        Returns:
            The mask, or None when neither exists.
        """
        if self.bulk_mask is not None:
            return self.bulk_mask
        walls = self.obstacles.walls
        return None if walls is None else walls.fluid_mask

    def thermal_label(self) -> str | None:
        """
        Return the energy population, when its equilibrium is configured.

        A face closure that rebuilds the population needs both.

        Returns:
            The label of the energy population, or None.
        """
        energy = self.physics.populations.energy_label
        if energy is not None and energy in (self.equilibria or {}):
            return energy
        return None

    @override
    def partials(self, field: torch.Tensor) -> Partials:
        return self.stencil.partials(field)

    @override
    def enable_dd_debug(self, enabled: bool) -> None:
        super().enable_dd_debug(enabled)
        self.transport.dd_stage_sync_debug = enabled

    # -------------------------------------------------------------------------------- #
    #                             RECORDING AND TELEMETRY                              #
    # -------------------------------------------------------------------------------- #

    @override
    def recording_geometry(self) -> RecordingGeometry:
        """
        Collect the geometry to record: the walls, the immersed obstacles and the faces.

        The walls give their solid cells and cell-map overlays. The immersed obstacles and
        the domain faces give their overlays.

        Returns:
            The recording geometry.
        """
        grid = self.context.layout.local_grid
        manager = self.obstacles.walls
        solid = None if manager is None else manager.solid_mask
        cell_maps = (
            [] if solid is None or manager is None else manager.cell_map_overlays()
        )
        solid, blanked, immersed = immersed_geometry(solid, self.obstacles.immersed)
        conditions = (
            []
            if self.boundary_conditions is None
            else self.boundary_conditions.conditions
        )
        return assemble_recording_geometry(
            grid,
            numeric=self.numeric,
            solid=solid,
            blanked=blanked,
            overlays=[
                *cell_maps,
                *immersed,
                *(
                    layer
                    for condition in conditions
                    for layer in face_overlays(
                        condition, grid, device=self.numeric.device
                    )
                ),
            ],
        )

    def rollout_snapshot_suffix(
        self,
        *,
        accepted_step: int,
        t: float,
        fields: Fields,
    ) -> str:
        """
        Return the time unit and the convective time for the snapshot line.

        Args:
            accepted_step: The accepted steps taken so far. Unused.
            t: The time of the snapshot. Unused.
            fields: The carrier after the step.

        Returns:
            The text ``t_unit=… t_conv=…``, with the parts that the run has.
        """
        del accepted_step, t
        parts: list[str] = []
        time_unit = self.context.units.system.symbols.get("time")
        if time_unit is not None:
            parts.append(f"t_unit={time_unit}")
        if "time_convection" in fields.observables:
            t_conv = latest(fields.observables["time_convection"])
            parts.append(f"t_conv={format_metric_value(t_conv)}")
        return " ".join(parts)

    def rollout_record_step_metrics(
        self, *, accepted_step: int, fields: Fields
    ) -> None:
        """
        Record how hard the stabilizer worked on the step just taken.

        The record is ``lbm.stabilizer`` in the run's statistics: the cadence log, the
        trackers and the rollout summary.

        Args:
            accepted_step: The index of the accepted step. The method ignores it.
            fields: The carrier after the step.
        """
        del accepted_step
        statistics = self.simulation_statistics
        if statistics is None:
            return
        collision = self.collision
        if collision is None or collision.stabilizer is None:
            return
        sample = collision.stabilizer.step_diagnostics(fields)
        if sample is not None:
            statistics.record("lbm.stabilizer", sample)

    # -------------------------------------------------------------------------------- #
    #                       COMPONENT STATE AND RUNTIME CONTROL                        #
    # -------------------------------------------------------------------------------- #

    @override
    def stateful_components(self) -> dict[str, ComponentState]:
        found = super().stateful_components()
        for label, equilibrium in self.equilibria.items():
            found[f"equilibrium/{label}"] = equilibrium
        if self.forcing_term is not None:
            found["forcing_term"] = self.forcing_term
        return found

    @override
    def statistics_owners(self) -> dict[str, StatisticsOwner]:
        found = super().statistics_owners()
        if self.collision is not None:
            found["collision"] = self.collision
        if self.subgrid.eddy is not None:
            found["eddy"] = self.subgrid.eddy
        if self.collision is not None and self.collision.stabilizer is not None:
            found["stabilizer"] = self.collision.stabilizer
        if self.subgrid.effective is not None and (
            learned := self.subgrid.effective.learned
        ):
            found["effective_viscosity"] = learned
        for label, equilibrium in self.equilibria.items():
            found[f"equilibrium/{label}"] = equilibrium
        return found

    @override
    def learned_components(self) -> dict[str, LearnedComponent]:
        found: dict[str, LearnedComponent] = {}
        if self.collision is not None and isinstance(
            self.collision.stabilizer, LearnedComponent
        ):
            found["stabilizer"] = self.collision.stabilizer
        if self.subgrid.effective is not None and (
            learned := self.subgrid.effective.learned
        ):
            found["effective_viscosity"] = learned
        for label, equilibrium in self.equilibria.items():
            if isinstance(equilibrium, LearnedComponent):
                found[label] = equilibrium
        for label, learned in self.learned_collisions.items():
            if isinstance(learned, LearnedCollision):
                found[learned_collision_name(label)] = learned
        return found

    @override
    def after_runtime_control(self, fields: Fields | None = None) -> None:
        """
        Follow a control action with the bulk mask and the half-step source terms.

        A control action may have moved an obstacle, so the bulk mask follows it. It may
        have changed a source, whose half-step terms then move to the new level.

        Args:
            fields: The carrier. None means the method does nothing.
        """
        if fields is None:
            return
        self.sync_bulk_mask_from_boundaries(fields)
        if self.forcing_term is not None:
            recenter_driven_forcing(self, fields)

    # -------------------------------------------------------------------------------- #
    #                                      CHECKS                                      #
    # -------------------------------------------------------------------------------- #

    @override
    def validation_checks(self, plan: ScaleReport) -> list[CheckResult]:
        """
        Add the stability row of BGK to the startup checks.

        The row tests the time scale against the least one at which BGK on this velocity
        set is stable at the speed of the plan (:func:`check_bgk_stability`). The bound
        holds for the plain BGK collision on the second-order polynomial equilibrium.
        Any other collision, a stabilizer or learned collision that moves the time
        scale, or another closure of ``F`` makes it meaningless. The row then says that
        it was not applied.

        Args:
            plan: The scale report of the run.

        Returns:
            The row, or an empty list when the plan has no speed or time scale.
        """
        collision = self.collision
        closure = self.equilibria["F"] if "F" in self.equilibria else None
        reason = None
        if not isinstance(collision, BGK):
            reason = (
                f"the collision is {type(collision).__name__}, not the single-relaxation "
                "BGK that the bound is for"
            )
        elif not isinstance(collision.stabilizer, NumericBGK):
            reason = "a stabilizer changes the time scale that BGK relaxes with"
        elif self.learned_collisions:
            reason = "a learned collision replaces BGK"
        elif not isinstance(closure, Polynomial):
            reason = (
                "the equilibrium of F is not the second-order polynomial that the "
                "bound is for"
            )
        row = check_bgk_stability(
            plan,
            self.context.units.system.tolerances,
            lattice=self.lattice,
            not_applied=reason,
        )
        return [] if row is None else [row]

    @override
    def refuse_unmet_reads(self, catalog: VariableCatalog) -> None:
        """
        Refuse a run that reads a variable it does not declare.

        The physics, the collision, the equilibria and the stabilizer read variables.

        Args:
            catalog: The variables the run declares.
        """
        components: dict[str, ReadsVariables] = {
            f"the {label} equilibrium {type(equilibrium).__name__}": equilibrium
            for label, equilibrium in self.equilibria.items()
        }
        for kind, component in (
            ("physics", self.physics),
            ("collision", self.collision),
            (
                "stabilizer",
                None if self.collision is None else self.collision.stabilizer,
            ),
            *self.subgrid.present.items(),
        ):
            if component is not None:
                components[f"the {type(component).__name__} {kind}"] = component
        catalog.refuse_unmet_reads(
            {who: component.reads for who, component in components.items()}
        )

    # -------------------------------------------------------------------------------- #
    #                                    REFINEMENT                                    #
    # -------------------------------------------------------------------------------- #

    @override
    def refinement_patch(
        self, config: PatchConfig, *, periodic_axes: Collection[int]
    ) -> Patch:
        """
        Build the slab, padded by ``ratio`` fine cells.

        The padding is how far the explosion reaches.

        Args:
            config: The patch configuration.
            periodic_axes: The axes of the coarse level that wrap.

        Returns:
            The padded patch.
        """
        patch = Patch.of(
            config,
            counts=self.context.grid.counts,
            periodic_axes=periodic_axes,
            ghost=config.ratio,
        )
        LbmHierarchy.require_slab(patch)
        return patch

    @override
    def refined_run[R: SolverRunConfig](self, run_cfg: R, patch: Patch) -> R:
        """
        Build the coarse run on the padded patch's cells, stepping a ratio-th as long.

        The run is the same fluid at a ratio-th of the cell, in acoustic scaling.

        Args:
            run_cfg: The coarse run.
            patch: The padded patch.

        Returns:
            The run of the patch.

        Raises:
            ValueError: If the coarse run does not state the time step in
                ``discretization.temporal.resolution``.
        """
        fine = refined_run(run_cfg, patch, counted_in_cells=uses_lattice_units(run_cfg))
        temporal = fine.case.discretization.temporal
        if not isinstance(temporal.resolution, float):
            raise ValueError(
                "a refined lattice Boltzmann run needs the coarse time step stated: "
                f"discretization.temporal.resolution, got {temporal.resolution!r}"
            )
        if not uses_lattice_units(run_cfg):
            temporal.set_resolution(temporal.resolution / patch.ratio)
        return fine

    @override
    def refine(self, fine: BaseSolver, patch: Patch) -> None:
        assert isinstance(fine, LBMSolver)
        self.refinement = LbmHierarchy(self, fine, patch)
