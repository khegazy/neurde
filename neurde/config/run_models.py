# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define SolverRunConfig for a library and NeurdeRunConfig for an app.

``SolverRunConfig`` holds the case, the precision and what a run records and is
controlled by. ``NeurdeRunConfig`` adds the task, the data, the paths, the launch and the
plots. Their validators hold the checks that relate the fields. A check that needs the
physics registry or the calculator registry is in :mod:`neurde.runtime.run_checks`,
because those lie above the config layer.

Hydra composes one root of this type for each invocation of an app. The checks relate
the case, the model and the task, which are separate schemas, so they live in the one
config that holds all three.
"""

from __future__ import annotations

from typing import Self, override

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from neurde.config.collisions.common.base_collision import (
    CollisionConfigBase,
    LearnedScaleCollision,
    NumericCollision,
)
from neurde.config.collisions.learned.learned_collisions import FullyLearnedCollision
from neurde.config.common.normalization import (
    NoNormalizationConfig,
    NormalizationConfig,
)
from neurde.config.components.closure_base import ClosureConfig
from neurde.config.components.domain_decomposition import DomainDecompositionConfig
from neurde.config.components.drivers import (
    SOURCES_PREFIX,
    collect_obstacle_drivers,
    collect_source_drivers,
)
from neurde.config.components.forcing import MultipoleSourcesForcingTermConfig
from neurde.config.components.io import IOConfig
from neurde.config.components.launch import DistributedConfig, LaunchConfig
from neurde.config.components.learned_closure import LearnedClosure
from neurde.config.components.model import ModelConfig
from neurde.config.components.paths import PathsConfig, RequiredPath
from neurde.config.components.plots import PlotsConfig
from neurde.config.components.precision import PrecisionConfig
from neurde.config.components.runtime_control import (
    RuntimeControlConfig,
    TrackConfig,
)
from neurde.config.components.runtime_logging import RuntimeLoggingConfig
from neurde.config.components.training import SYNTHETIC_DATA_TYPE
from neurde.config.simulation_models import SimulationConfig
from neurde.config.task_models import (
    DEPLOY_TASKS,
    TRAIN_TASKS,
    EvalTaskConfig,
    TaskConfig,
    TrainComponentTaskConfig,
    TrainSolverTaskConfig,
    TrainSurrogateTaskConfig,
    rollout_dataset,
    task_label,
    trains_or_scores_the_collision,
)


class SolverRunConfig(BaseModel):
    """
    What a solver is built from.

    The config holds the case, the precision that it computes in, and what a run of it
    records and is controlled by. A library names this part of a run
    (:func:`neurde.build_solver`). The apps add what launches, trains and files a run
    (:class:`NeurdeRunConfig`).
    """

    model_config = ConfigDict(extra="forbid")

    # The case: its physics, grid and config-group selections.
    simulation: SimulationConfig
    # The dtype of the physics, the data and the weights, and the mixed precision of
    # learned networks.
    precision: PrecisionConfig = Field(default_factory=PrecisionConfig)
    # The machine-learning normalization of the variables that the solver reads, which the
    # solver undoes. It is a run-wide choice and not a fact about the physics of the case.
    data_normalization: NormalizationConfig = Field(
        default_factory=NoNormalizationConfig
    )
    # How the grid splits across ranks. The default is disabled.
    domain_decomposition: DomainDecompositionConfig = Field(
        default_factory=DomainDecompositionConfig
    )
    # How a rollout is written: backend, async queue, compression and sidecars.
    io: IOConfig = Field(default_factory=IOConfig)
    # The step cadence of logging, validation and periodic checkpoints.
    runtime_logging: RuntimeLoggingConfig = Field(default_factory=RuntimeLoggingConfig)
    # The time-dependent control: tracks, bindings, alarms and signals. `None` runs
    # without control.
    runtime_control: RuntimeControlConfig | None = None
    # The learned closures and the collision of a deployed run: ``model=<name>``.
    model: ModelConfig | None = None
    # The simulations of the further entries of ``data``, in their order, which compose
    # fills. ``case`` is that of the first entry.
    other_simulations: list[SimulationConfig] = Field(default_factory=list)
    # Where the learned components of the run start from, by component: ``solver`` (the
    # whole solver, or the surrogate), the population label of a closure, or
    # ``collision``. Each is a checkpoint file or a training run, which compose names by
    # the file it holds.
    weights: dict[str, RequiredPath] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _fold_drivers(self) -> Self:
        """
        Fold the ``drive:`` blocks of the case into ``runtime_control``.

        The blocks are those of the obstacles and of the multipole sources. This is
        the one place where a ``drive:`` becomes a track and a binding. A case from
        Hydra and a case built in Python reach it alike. The fold is a function of the
        owners and of the tracks written by hand, so folding a run again changes
        nothing.

        Returns:
            The run, with the tracks and bindings of its drivers in ``runtime_control``.
        """
        forcing = self.simulation.physics.forcing_term
        sources = (
            [source.model_dump(exclude_none=True) for source in forcing.sources]
            if isinstance(forcing, MultipoleSourcesForcingTermConfig)
            else None
        )
        control = collect_source_drivers(
            sources,
            collect_obstacle_drivers(self.simulation.obstacles, self.runtime_control),
        )
        if control is not self.runtime_control:
            self.runtime_control = control
        return self

    @model_validator(mode="after")
    def _a_run_that_cannot_be_decomposed_is_not(self) -> Self:
        """
        Refuse a decomposed domain beside what has no halo exchange.

        The finite-volume step has no halo exchange. A refined patch is one block on one
        rank. Runtime control drives the coarse level only, so a patch has no control.

        Returns:
            The run itself.

        Raises:
            ValueError: If the domain is decomposed and the solver is the finite-volume solver or the case
                is refined, or if a refined case has runtime control.
        """
        if self.domain_decomposition.enabled:
            if self.simulation.solver.type == "finite_volume":
                raise ValueError(
                    "domain_decomposition.enabled is not supported with "
                    "solver.type=finite_volume: the finite-volume step has no halo exchange "
                    "(FiniteVolumeSolver._single_step_comm)."
                )
            if self.simulation.refinement is not None:
                raise ValueError(
                    "refinement is not supported with domain_decomposition: a "
                    "patch is one block on one rank"
                )
        if self.simulation.refinement is not None and self.runtime_control not in (
            None,
            RuntimeControlConfig(),
        ):
            raise ValueError(
                "refinement is not supported with runtime control: its tracks "
                "drive the coarse level only"
            )
        return self

    @model_validator(mode="after")
    def _check_tracks(self) -> Self:
        """Check each track against its function: only the run knows its group."""
        from neurde.config.tracks import build_tracks, control_track_kinds

        control = self.runtime_control
        if control is not None:
            tracks = build_tracks(
                control, control_track_kinds(control, self.simulation_name)
            )
            # Each track is kept as its validated form, defaults included. So two
            # spellings of one track (``t0: 0`` and ``t0: 0.0``, a default written out
            # or left off) are one config and hash to one identity.
            self.runtime_control = control.model_copy(
                update={
                    "tracks": {
                        name: TrackConfig(
                            type=track.kind.name,
                            time=track.time_base,
                            enabled=track.enabled,
                            **track.params,
                        )
                        for name, track in tracks.items()
                    }
                }
            )
        return self

    @model_validator(mode="after")
    def _check_source_bindings(self) -> Self:
        """Require a binding on a source to name a declared ``control_id``."""
        control = self.runtime_control
        if control is None:
            return self
        forcing = self.simulation.physics.forcing_term
        declared = (
            {s.control_id for s in forcing.sources if s.control_id}
            if isinstance(forcing, MultipoleSourcesForcingTermConfig)
            else set()
        )
        prefix = ".".join(SOURCES_PREFIX) + "."
        for binding in control.bindings:
            if binding.target.startswith(prefix):
                source = binding.target.removeprefix(prefix).partition(".")[0]
                if source not in declared:
                    raise ValueError(
                        f"binding {binding.target!r} names source {source!r}, which no "
                        f"source declares as `control_id`; the case has {sorted(declared)}"
                    )
        return self

    @model_validator(mode="after")
    def _a_learned_collision_stands_in_for_the_whole_relaxation(self) -> Self:
        """
        Refuse the case options that a learned collision makes void.

        A learned collision relaxes a population by a network that reads neither the
        relaxation time nor the scale that an entropic collision sets. The network conserves what
        it was told to conserve. So what acts on the numeric collision through those has
        nothing to act on. The checks that need the physics registry are in
        :func:`~neurde.runtime.run_checks.check_run_against_registries`.

        Returns:
            The config itself.

        Raises:
            ValueError: If the case is a finite-volume case or the physics has a forcing term.
                Also if a subgrid closure is active.
        """
        learned = self.model.collision if self.model else None
        if not isinstance(learned, FullyLearnedCollision) or not self.deploy:
            return self
        if self.simulation.solver.type == "finite_volume":
            raise ValueError(
                "model.collision replaces the collision of a lattice Boltzmann "
                "population, and a finite-volume case has none"
            )
        if self.simulation.physics.forcing_term is not None:
            raise ValueError(
                "a learned collision does not take a forcing term: the force shifts the "
                "equilibrium the collision relaxes towards, and the network conserves "
                "the momentum of the populations it is given"
            )
        subgrid = self.simulation.subgrid
        if active := [
            name
            for name, closure in (
                ("eddy", subgrid.eddy),
                ("effective", subgrid.effective),
                ("shock", subgrid.shock),
            )
            if closure is not None
        ]:
            raise ValueError(
                f"subgrid.{active[0]} adds to the relaxation time, which a "
                "learned collision does not read: it would have no effect"
            )
        return self

    @property
    def deploy(self) -> bool:
        """
        Whether the learned closures and collision replace the numeric ones.

        The learned ones are those of the model. The numeric ones are those of the case.
        A solver that names a model runs it. A run of an app runs it on the tasks
        that deploy it (:class:`NeurdeRunConfig`).
        """
        return self.model is not None

    @property
    def equilibrium_closures(self) -> dict[str, ClosureConfig] | None:
        """
        The closure of each population that this task runs.

        Simulate runs the ``equilibrium_closure`` of the case. A deploy task
        lays the closures of the model over it, for each population. So a model that
        learns only ``G`` keeps the numeric ``F`` of the case. A learned closure that
        states no ``reference_equilibrium`` takes the block of the numeric one that it replaces.
        """
        simulate = dict(self.simulation.equilibrium_closure or {})
        if not self.deploy:
            return simulate or None
        merged = {
            **simulate,
            **((self.model.equilibrium_closure if self.model else None) or {}),
        }
        for dist, closure in merged.items():
            numeric = simulate.get(dist)
            if (
                isinstance(closure, LearnedClosure)
                and closure.reference_equilibrium is None
                and numeric is not None
                and not isinstance(numeric, LearnedClosure)
            ):
                merged[dist] = closure.model_copy(
                    update={"reference_equilibrium": numeric}
                )
        return merged or None

    @property
    def collision(self) -> CollisionConfigBase | None:
        """
        The collision block that this task runs.

        It is the model's block when the task deploys a model that states one.
        Otherwise it is the case's, which may be ``None`` on a finite-volume case. No
        check compares the two: the case describes the simulation that made the data.
        """
        if self.deploy and self.model is not None and self.model.collision is not None:
            return self.model.collision
        return self.simulation.collision

    @property
    def simulation_name(self) -> str:
        """
        The case path ``<group>/<case>`` that resolves the group directory.

        A case without a group gives its id alone. For example ``acoustic/mvp``.
        """
        group = self.simulation.group
        case_id = self.simulation.id
        if group:
            return f"{group}/{case_id}"
        return case_id


class NeurdeRunConfig(SolverRunConfig):
    """
    The top-level config of one invocation of an app.

    It is a solver config with the task, the data, the paths, the launch and the plots
    of the run around it.
    """

    # The task that the app runs, selected with `task=<name>`. The `name` field tags
    # each member of the union.
    task: TaskConfig
    # The datasets that a training run reads (``data=[a,b]``), each ``<group>/<case>``
    # with an optional identity key. The case of the run is the record of the first.
    # Empty means the case of the run alone.
    data: list[str] = Field(default_factory=list)
    # The process layout of the run: one process, torchrun or Slurm.
    distributed: DistributedConfig = Field(default_factory=DistributedConfig)
    # Where the run reads and writes: the data root, the run directory and the resume
    # directory.
    paths: PathsConfig = Field(default_factory=PathsConfig)
    # The device, seed, data loading, tracker and Slurm job of the run.
    launch: LaunchConfig = Field(default_factory=LaunchConfig)
    # The plotting settings of the train, eval and simulate apps.
    plots: PlotsConfig = Field(default_factory=PlotsConfig)

    @model_validator(mode="after")
    def _a_refinement_is_the_simulations(self) -> NeurdeRunConfig:
        """
        Refuse a refined patch on a task other than ``simulate``.

        A simulation steps and records a refined patch. A task that trains on or
        evaluates a rollout reads no patch and would build one for nothing.

        Returns:
            The config itself.

        Raises:
            ValueError: If ``refinement`` is set and the task is not ``simulate``.
        """
        if self.simulation.refinement is not None and self.task.name != "simulate":
            raise ValueError(
                f"refinement refines the grid of a simulation, and {self.task.name} "
                "reads no patch: take it off the case or run task=simulate"
            )
        return self

    @model_validator(mode="after")
    def _a_model_fits_its_task(self) -> Self:
        """
        Require that a training task has something to train.

        A finite-volume case has nothing that a task trains. A collision task, which
        trains or scores the collision alone, needs one of the two collisions that
        train alone.

        Returns:
            The config itself.

        Raises:
            ValueError: If a training task runs on a finite-volume case, or the model lacks the
                learned part that the task trains.
        """
        if (
            self.simulation.solver.type == "finite_volume"
            and self.task.name in TRAIN_TASKS
        ):
            raise ValueError(
                f"{task_label(self.task)} trains a learned closure or collision, and "
                "a finite-volume case has none: its solver is not learned"
            )
        learned = self.model.equilibrium_closure if self.model else None
        collision = self.model.collision if self.model else None
        label = task_label(self.task)
        what = (
            "a collision that trains alone (model.collision): a learned scale, such as "
            "a learned entropic BGK or a learned KBC"
        )
        needs = {
            "train_closure": (learned, "a learned closure"),
            "train_collision": (isinstance(collision, LearnedScaleCollision), what),
            # With no learned collision, the eval scores the case's numeric one.
            "eval_collision": (
                collision is None
                or isinstance(collision, LearnedScaleCollision | NumericCollision),
                what,
            ),
            "train_solver": (
                learned or (collision and not isinstance(collision, NumericCollision)),
                "a learned closure or collision",
            ),
        }
        if label in needs and not needs[label][0]:
            raise ValueError(
                f"{label} needs {needs[label][1]}: choose a model "
                "with model=<name> (models/<name>.yaml)"
            )
        return self

    @model_validator(mode="after")
    def _data_is_a_mixture_this_task_can_train_on(self) -> NeurdeRunConfig:
        """
        Require ``data`` to be a mixture that this task can train on.

        ``data`` lists the rollouts that a closure or collision is pretrained on, or
        that a solver is trained on.

        Returns:
            The config itself.

        Raises:
            ValueError: If ``data`` lists a case twice or its first case is not the case
                of the run. Also if the task cannot train on several cases or
                ``paths.dataset_path`` is set.
        """
        if not self.data:
            return self
        task = self.task
        if len(set(self.data)) != len(self.data):
            raise ValueError(f"data lists a case twice: {self.data}")
        if not f"{self.data[0]}/".startswith(f"{self.simulation_name}/"):
            raise ValueError(
                f"data lists the cases a run trains on and its first is the run's case "
                f"({self.simulation_name}), not {self.data[0]}"
            )
        if len(self.data) == 1:
            return self
        dataset = rollout_dataset(task)
        if (
            not isinstance(task, TrainComponentTaskConfig | TrainSolverTaskConfig)
            or dataset is None
            or dataset.data_type == SYNTHETIC_DATA_TYPE
        ):
            raise ValueError(
                f"{task_label(task)} does not train on several cases: only "
                "train_component and train_solver read a mixture of rollouts"
            )
        if self.paths.dataset_path is not None:
            raise ValueError(
                "paths.dataset_path names one rollout file: a mixture finds each case's "
                "own"
            )
        return self

    @model_validator(mode="after")
    def _weights_name_components_this_task_loads(self) -> NeurdeRunConfig:
        """
        Require each ``weights`` entry to name a component that the task builds.

        Returns:
            The config itself.

        Raises:
            ValueError: If ``weights`` names a component that the task loads no weights
                into.
        """
        task = self.task
        if isinstance(task, TrainComponentTaskConfig) and task.target == "closure":
            assert task.population is not None
            names = {task.population}
        elif trains_or_scores_the_collision(task):
            names = {"collision"} if self.loads_weights else set()
        elif isinstance(
            task,
            TrainSolverTaskConfig | TrainSurrogateTaskConfig | EvalTaskConfig,
        ):
            names = {"solver"}
            names |= {
                label
                for label, closure in (self.equilibrium_closures or {}).items()
                if isinstance(closure, LearnedClosure)
            }
            if self.collision is not None and not isinstance(
                self.collision, NumericCollision
            ):
                names.add("collision")
        else:
            names = set()
        unknown = sorted(set(self.weights) - names)
        if unknown:
            raise ValueError(
                f"weights names {unknown}, which {task_label(task)} loads no weights into "
                f"(it builds {sorted(names) or 'no learned component'})"
            )
        return self

    @property
    @override
    def deploy(self) -> bool:
        """
        Whether this task runs the trained (deployed) closures and collision.

        An ``eval`` task with no ``model`` and no ``weights`` runs the numeric ones.
        """
        if isinstance(self.task, EvalTaskConfig):
            return self.model is not None or bool(self.weights)
        return self.task.name in DEPLOY_TASKS

    @property
    def loads_weights(self) -> bool:
        """
        Whether this task loads trained weights into what it builds.

        A task that deploys a model loads them. A collision trained or scored alone
        loads them only when it is learned: a numeric collision has nothing to load.
        """
        return self.deploy and not (
            trains_or_scores_the_collision(self.task)
            and isinstance(self.collision, NumericCollision)
        )
