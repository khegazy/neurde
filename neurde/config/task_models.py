# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the config of each task of an app, tagged by ``name``.

Each class holds the knobs of one task, such as ``simulate``, ``train_solver`` or
``eval``. ``TaskConfig`` is their tagged union. ``TRAIN_TASKS``, ``EVAL_TASKS``
and ``DEPLOY_TASKS`` group the task names.

``run_models``, the standalone run configs, the Hydra compose code and
``neurde.training`` import the file. The standalone apps (``visualize`` and
``analyze_periodic_flow``) take a task without a case, so the tasks sit apart from
``run_models``.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from neurde.config.components.evaluation import (
    ComponentEvalConfig,
    EvalDatasetBaseConfig,
)
from neurde.config.components.training import DatasetTrainConfig, TrainerTrainConfig


class SimulateTaskConfig(BaseModel):
    """The ``simulate`` task, which generates the data of a case."""

    model_config = ConfigDict(extra="forbid")

    # The tag that selects this task in the ``TaskConfig`` union.
    name: Literal["simulate"] = "simulate"


class OptimizeGridTaskConfig(BaseModel):
    """The task that derives the grid of a case from its physics."""

    model_config = ConfigDict(extra="forbid")

    # The tag that selects this task in the ``TaskConfig`` union.
    name: Literal["optimize_grid"] = "optimize_grid"
    # True also writes the preprocessing file of the case, which simulate, train and
    # eval read. False writes only the copy in the run directory.
    write_preprocessing: bool = True


type TierLayout = Literal["auto", "tiers", "flat"]
"""
The place where a coarse-graining run writes its output.

``tiers`` writes ``tiers/<N>/`` under the simulation directory. ``flat`` writes a file
under ``output_dir``. ``auto`` writes a tier when the run finds a simulation directory.
"""

type TimeMethod = Literal["last", "mean", "center"]
"""
How a window of fine steps becomes one coarse frame.

``last`` takes the frame at the last step of the window, which is the state of a coarse
run there. ``center`` takes the frame at its middle. ``mean`` takes the mean of the
frames of the window.
"""


type ChunksSpec = dict[str, int] | Literal["auto"]
"""Dask chunk sizes by axis name (``T``, ``X0``, ...), or ``auto``."""


class CoarseGrainSettings(BaseModel):
    """
    The settings of a coarse-graining run that the task and the app both state.

    ``CoarseGrainTaskConfig`` adds what a composed run resolves (the input, the output
    and the tier). ``CoarseGrainConfig`` in ``neurde.data.coarse_graining.config`` adds
    the resolved paths. The fields are written once, here.
    """

    model_config = ConfigDict(extra="forbid")

    # ``all``, or a dataset path or a list of dataset paths. The run drops the vorticity
    # from the input and recomputes it.
    datasets: str | list[str] = "all"
    # Paths or base names that ``datasets = all`` skips. A run with an explicit list
    # ignores this setting and logs a warning.
    ignore_datasets: list[str] = Field(default_factory=list)
    # True skips the run when the output file already exists.
    skip_existing: bool = False
    # The number of fine time steps in each coarse frame. ``auto`` rounds the ratio of
    # fine to coarse cells along the last spatial axis, with a minimum of 1.
    temporal_factor: int | Literal["auto"] = "auto"
    # The frame that a window of ``temporal_factor`` fine steps gives. ``TimeMethod``
    # explains the choices.
    time_method: TimeMethod = "last"
    # ``box`` averages blocks of fine cells. ``spectral_cutoff`` keeps the Fourier modes
    # that the coarse grid resolves.
    filter: Literal["box", "spectral_cutoff"] = "box"
    # How the run recomputes the vorticity from the coarse velocity. ``spectral`` and
    # ``finite_difference`` name the method. ``none`` skips the recompute. ``auto``
    # reads the ``boundary_conditions`` attribute of the file and uses ``spectral`` for
    # a periodic case.
    vorticity: Literal["auto", "spectral", "finite_difference", "none"] = "auto"
    # Dask chunk sizes, in fine cells, by axis name (``T``, ``X0``, ``X1``, ...), or
    # ``auto``. The run rounds each size up to a multiple of the coarsening factor of
    # its axis.
    chunks: ChunksSpec = "auto"
    # The Dask scheduler: ``sync``, ``threads`` or ``processes``. ``mpi`` gives each MPI
    # rank one spatial brick and runs Dask ``sync`` on each rank.
    scheduler: Literal["sync", "threads", "processes", "mpi"] = "sync"
    # The MPI ranks along each spatial axis for ``scheduler = mpi``. The product must
    # equal the number of ranks. None infers the mesh.
    mesh_shape: list[int] | None = None
    # True asks for confirmation of the settings on the terminal before the run starts.
    debug: bool = False


class CoarseGrainTaskConfig(CoarseGrainSettings):
    """
    The ``coarse_grain`` task, which filters a rollout onto a coarser grid.

    The task adds to the shared settings what a composed run resolves into the app's
    paths. Its ``tier_layout`` is ``tiers``, and the app's is ``auto``. Its
    ``targets_spatial`` is unset, and the app's is ``[128, 128]``.
    """

    # The tag that selects this task in the ``TaskConfig`` union.
    name: Literal["coarse_grain"] = "coarse_grain"
    # The rollout to coarsen. None takes ``paths.dataset_path``, else the rollout of
    # ``source_tier`` in the simulation directory.
    input_file: str | None = None
    # The tier to coarsen: ``full`` or the number of cells of a coarse copy. ``none``,
    # an empty string and None also mean ``full``. Read only when ``input_file`` and
    # ``paths.dataset_path`` are unset.
    source_tier: int | str | None = "full"
    # The directory of the output when ``tier_layout`` is ``flat``. None means the
    # simulation directory of the run.
    output_dir: str | None = None
    # The simulation directory that holds ``tiers/full/``. None means the simulation
    # directory of the run.
    simulation_dir: str | None = None
    # Where the output goes: ``tiers/<N>/`` of the simulation directory, a file under
    # ``output_dir`` (``flat``), or either by what the run finds (``auto``).
    tier_layout: TierLayout = "tiers"
    # The number of cells of the coarse grid along each spatial axis. None takes
    # ``coarse_grain.targets_spatial`` of the case and raises when the case sets none.
    targets_spatial: list[int] | None = None


class TrainTaskConfig(BaseModel):
    """A task that trains and carries the configuration of the trainer."""

    model_config = ConfigDict(extra="forbid")

    # The training settings: loop, dataset, optimizer and scheduler. The trainer reads
    # them as ``task.train``.
    train: TrainerTrainConfig

    # The budget of ``train.loop`` that this task cannot run without, if any.
    LOOP_BUDGET: ClassVar[Literal["epochs", "curriculum"] | None] = None

    @model_validator(mode="after")
    def _the_loop_states_the_budget_of_the_task(self) -> Self:
        """
        Refuse a loop block that lacks the budget this task trains with.

        A task with no ``loop`` block trains one epoch.

        Returns:
            The config itself.

        Raises:
            ValueError: If ``train.loop`` is set and lacks the budget of the task.
        """
        loop = self.train.loop
        if loop is None or self.LOOP_BUDGET is None:
            return self
        if getattr(loop, self.LOOP_BUDGET) is None:
            task = type(self).model_fields["name"].default
            raise ValueError(
                f"task.train.loop.{self.LOOP_BUDGET} is required for {task} training"
            )
        return self


class EvalTaskConfig(BaseModel):
    """
    The ``eval`` task, which evaluates a solver or the collision of one.

    A run with no ``model`` and no ``weights`` evaluates the numeric solver, which has
    no learned weights or checkpoints.
    """

    model_config = ConfigDict(extra="forbid")

    # The tag that selects this task in the ``TaskConfig`` union.
    name: Literal["eval"] = "eval"
    # What the task evaluates. ``solver`` rolls the solver out and scores the forecast.
    # ``collision`` scores the learned collision alone on snapshots of a rollout.
    target: Literal["solver", "collision"] = "solver"
    # The evaluation settings: dataset, forecast and evaluation terms. The evaluation
    # reads them as ``task.eval``.
    eval: ComponentEvalConfig


class TrainComponentTaskConfig(TrainTaskConfig):
    """
    The ``train_component`` task, which trains one learned component on its own.

    The component sees snapshots of a rollout, or a synthetic stream, and no solver
    step.
    """

    # The tag that selects this task in the ``TaskConfig`` union.
    name: Literal["train_component"] = "train_component"
    # The loop budget of this task: ``train.loop.epochs``.
    LOOP_BUDGET: ClassVar[Literal["epochs", "curriculum"] | None] = "epochs"
    # The component the task trains. ``closure`` is the equilibrium closure of one
    # population. ``collision`` is the learned collision, which trains alone.
    # Compose takes the one the model learns when the model learns only
    # one.
    target: Literal["closure", "collision"]
    # The label of the population whose closure the task trains. A ``closure`` task
    # states it, or compose takes it from a model that learns one population. A
    # ``collision`` task has none.
    population: str | None = None

    @model_validator(mode="after")
    def _a_population_belongs_to_a_closure(self) -> Self:
        """
        Require the population of a closure task, and refuse one on a collision task.

        Returns:
            The config itself.

        Raises:
            ValueError: If a closure task has no population, or a collision task has
                one.
        """
        if self.target == "closure" and self.population is None:
            raise ValueError(
                "task.population names the closure that train_component trains"
            )
        if self.target == "collision" and self.population is not None:
            raise ValueError(
                "task.population belongs to target=closure: a collision task trains "
                "the one collision of the model"
            )
        return self


class TrainSolverTaskConfig(TrainTaskConfig):
    """
    The ``train_solver`` task.

    It trains the learned parts of the model (closures and collision) through the
    solver. :class:`~neurde.config.run_models.NeurdeRunConfig` requires at
    least one of them.
    """

    # The tag that selects this task in the ``TaskConfig`` union.
    name: Literal["train_solver"] = "train_solver"
    # The loop budget of this task: ``train.loop.curriculum``.
    LOOP_BUDGET: ClassVar[Literal["epochs", "curriculum"] | None] = "curriculum"


class TrainSurrogateTaskConfig(TrainTaskConfig):
    """The ``train_surrogate`` task, which trains a surrogate of the solver."""

    # The tag that selects this task in the ``TaskConfig`` union.
    name: Literal["train_surrogate"] = "train_surrogate"


class VisualizeTaskConfig(BaseModel):
    """The ``visualize`` task, which plots a rollout."""

    model_config = ConfigDict(extra="forbid")

    # The tag that selects this task in the ``TaskConfig`` union.
    name: Literal["visualize"] = "visualize"
    # The rollout file to plot.
    input_file: str
    # The directory of the plots. ``None`` means ``plots`` under ``paths.run_dir``.
    output_dir: str | None = None


class VerifyTaskConfig(BaseModel):
    """
    The ``verify`` task: acceptance against a paper or an analytic solution.

    It is not a pytest test.
    """

    model_config = ConfigDict(extra="forbid")

    # The tag that selects this task in the ``TaskConfig`` union.
    name: Literal["verify"] = "verify"
    # ``spinup`` rolls the case from its initial state. ``hold_analytic`` seeds the
    # analytic state first, then rolls.
    protocol: Literal["hold_analytic", "spinup"] = "spinup"
    # The number of solver steps to roll. None takes the temporal grid of the case. A
    # negative value raises.
    steps: int | None = None
    # True seeds the analytic state before the rollout, through the verify module of the
    # case. ``hold_analytic`` always seeds.
    seed_analytic: bool = False
    # True suppresses the rollout log lines.
    quiet: bool = False
    # Overrides of the soft ceilings of the case, by gate name. Empty keeps the gates of
    # the case.
    gates: dict[str, float] = Field(default_factory=dict)


class AnalyzePeriodicFlowTaskConfig(BaseModel):
    """The standalone post-hoc diagnostics of a grouped simulate rollout."""

    model_config = ConfigDict(extra="forbid")

    # The tag that selects this task in the ``TaskConfig`` union.
    name: Literal["analyze_periodic_flow"] = "analyze_periodic_flow"
    # The grouped rollout to analyze, an ``.h5``, ``.hdf5`` or ``.bp`` path. The task
    # has no default for it.
    input_file: str
    # The directory of the outputs. None means ``periodic_flow_diagnostics`` beside the
    # rollout.
    output_dir: str | None = None
    # The rollout reader backend. ``auto`` lets the reader choose.
    backend: Literal["auto", "hdf5", "adios2"] = "auto"
    # False writes no figures. The ``plots`` block of the run sets the figure backend
    # and format.
    make_plots: bool = True
    # The trajectory index in a multi-simulation file.
    sim: int = 0
    # The stride, in recorded slots, of the statistics time series. The series always
    # ends at the last recorded slot.
    sample_every: int = 1
    # The recorded slots to compute the energy spectra at. None takes the first and the
    # last recorded slot. A slot the rollout did not record raises.
    spectrum_steps: list[int] | None = None
    # The kinematic viscosity ``nu`` (length² / time) for the balance and Kolmogorov
    # diagnostics. It is not ``mu``.
    kinematic_viscosity: float | None = None
    # The grid spacing of the spectral derivatives, one value for every axis. None takes
    # ``discretization.spatial.resolution`` of the rollout, else 1.0 in lattice units.
    spacing: float | None = None
    # The time per step, for the time derivatives of the balance statistics.
    time_step: float = 1.0
    # The prefix of every output file name, as in ``<prefix>_statistics.csv``.
    output_prefix: str = "flow"
    # The recorded slots to compute structure functions at. None skips the structure
    # functions.
    structure_steps: list[int] | None = None
    # The largest shift of the structure functions, in cells. None takes ``max(1,
    # min(grid) // 4)``.
    structure_max_separation: int | None = None
    # The orders ``p`` of the structure-function moments ``S_p``.
    structure_orders: list[int] = Field(default_factory=lambda: [2, 4])
    # The recorded slots to compute two-point correlations at. None skips the
    # correlations.
    correlation_steps: list[int] | None = None
    # The largest shift of the correlations, in cells. None takes ``max(1, min(grid) //
    # 4)``.
    correlation_max_separation: int | None = None
    # The positive energy transfer rate ``epsilon`` of the compensated spectrum. None
    # leaves the compensated energy spectrum out.
    energy_transfer_rate: float | None = None
    # The positive downscale enstrophy transfer rate ``beta``. Only the 2D cascade
    # spectra use it. None leaves out the compensated direct-cascade spectrum.
    enstrophy_transfer_rate: float | None = None


TaskConfig = Annotated[
    SimulateTaskConfig
    | OptimizeGridTaskConfig
    | CoarseGrainTaskConfig
    | TrainComponentTaskConfig
    | TrainSolverTaskConfig
    | TrainSurrogateTaskConfig
    | EvalTaskConfig
    | VisualizeTaskConfig
    | VerifyTaskConfig
    | AnalyzePeriodicFlowTaskConfig,
    Field(discriminator="name"),
]


TRAIN_TASKS = frozenset(
    config.model_fields["name"].default for config in TrainTaskConfig.__subclasses__()
)
"""The names of the tasks that train."""

EVAL_TASKS = frozenset({EvalTaskConfig.model_fields["name"].default})
"""The names of the tasks that evaluate a rollout."""

DATA_TASKS = (
    TRAIN_TASKS | EVAL_TASKS | {CoarseGrainTaskConfig.model_fields["name"].default}
)
"""
The tasks that read a rollout that exists.

Each names its datasets with ``data=[...]`` and takes its simulation from their records.
"""

DEPLOY_TASKS = frozenset({"train_component", "train_solver", "train_surrogate", "eval"})
"""
The names of the tasks that run the trained closures and collision.

The simulate tasks run the numeric ones instead. So does an ``eval`` task with no
``model`` and no ``weights``.
"""


def rollout_dataset(
    task: TaskConfig,
) -> DatasetTrainConfig | EvalDatasetBaseConfig | None:
    """
    Return the dataset section of a train or eval task.

    Args:
        task: The task config.

    Returns:
        The dataset config that names the rollouts the task reads, or ``None`` for any
        other task.
    """
    if isinstance(task, TrainTaskConfig):
        return task.train.dataset
    if isinstance(task, EvalTaskConfig):
        return task.eval.dataset
    return None


def trains_or_scores_the_collision(task: TaskConfig) -> bool:
    """
    Tell whether a task works on the learned part of the collision, on its own.

    Args:
        task: The task config.

    Returns:
        ``True`` for ``train_component`` and ``eval`` with ``target=collision``.
    """
    return (
        isinstance(task, TrainComponentTaskConfig) and task.target == "collision"
    ) or (isinstance(task, EvalTaskConfig) and task.target == "collision")


def builds_one_component(task: TaskConfig) -> bool:
    """
    Tell whether a task builds one learned component and no lattice step.

    Args:
        task: The task config.

    Returns:
        ``True`` for ``train_component`` and for ``eval`` with ``target=collision``.
    """
    return isinstance(task, TrainComponentTaskConfig) or trains_or_scores_the_collision(
        task
    )


def task_label(task: TaskConfig) -> str:
    """
    Name a task for the directory and the tracker run of its outputs.

    Args:
        task: The task config.

    Returns:
        The task name, with the target of a component training or an evaluation: two
        runs of one case that train different components keep different directories.
    """
    if isinstance(task, TrainComponentTaskConfig):
        return f"train_{task.target}"
    if isinstance(task, EvalTaskConfig):
        return f"eval_{task.target}"
    return task.name


def parse_task_config(raw: object) -> TaskConfig:
    """
    Validate a raw ``task:`` block into the config of its task.

    An unknown ``name`` or an invalid field raises a pydantic validation error.

    Args:
        raw: The plain ``task:`` block, with its ``name`` key.

    Returns:
        The task config model that ``name`` selects.
    """
    from pydantic import TypeAdapter

    return TypeAdapter(TaskConfig).validate_python(raw)
