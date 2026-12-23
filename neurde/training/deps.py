# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The inputs of a trainer, fixed for the run, and the epoch budget they imply.

``TrainerDeps`` gathers the loaders, the config blocks and the objects that the trainer
reads. ``resolve_training_loop_budget`` gives the epoch count and the curriculum.

It is a separate file because ``build.py`` fills it from the run context and
``train.py`` takes it. The trainer then needs no compose objects. ``context.py`` is
imported here under ``TYPE_CHECKING`` only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from neurde.checkpoints.store import CheckpointStore
from neurde.config.components.closure_base import ClosureConfig
from neurde.config.components.launch import LaunchConfig
from neurde.config.components.plots import PlotTrainingConfig
from neurde.config.components.precision import PrecisionConfig
from neurde.config.components.runtime_logging import RuntimeLoggingConfig
from neurde.config.components.training import (
    SYNTHETIC_DATA_TYPE,
    CurriculumConfig,
    TrainerTrainConfig,
)
from neurde.data.sample import SupervisedDataLoader
from neurde.logging import NeurdeProcessLog
from neurde.logging.experiment import LoggerClass
from neurde.runtime.distributed.process import ProcessConfig
from neurde.training.case_models import CaseModels
from neurde.training.synthetic_stream import SyntheticStreamSchedule
from neurde.viz.figures.backends.base import Backend, get_backend

if TYPE_CHECKING:
    from neurde.training.context import TrainRunContext

ModelType = Literal["learned_closure", "collision", "solver", "surrogate"]


def resolve_training_loop_budget(
    *,
    model_type: str,
    train_config: TrainerTrainConfig,
) -> tuple[int, CurriculumConfig | None]:
    """
    Return the epoch count and the curriculum of a stage.

    Without a loop config the result is one epoch and no curriculum. A learned closure or
    collision run takes ``loop.epochs``, and one epoch for synthetic data. A solver run
    takes the sum of the epochs of its curriculum. Any other run takes ``loop.epochs``
    when set, else one epoch. The task config has checked that a loop states the budget
    its task needs.

    Args:
        model_type: The kind of model the run trains.
        train_config: The ``train`` block of the task.

    Returns:
        The number of epochs, and the solver curriculum or None.
    """
    loop_cfg = train_config.loop
    if loop_cfg is None:
        return 1, None

    if model_type in ("learned_closure", "collision"):
        if train_config.dataset.data_type == SYNTHETIC_DATA_TYPE:
            return 1, None
        assert loop_cfg.epochs is not None
        return loop_cfg.epochs, None

    if model_type == "solver":
        assert loop_cfg.curriculum is not None
        return sum(loop_cfg.curriculum.N_epochs), loop_cfg.curriculum

    return 1 if loop_cfg.epochs is None else loop_cfg.epochs, None


@dataclass(frozen=True, slots=True)
class TrainerDeps:
    """
    The inputs that stay fixed for a training run.

    Args:
        train_loader: The loader of the train split.
        eval_loaders: The evaluation loaders by label. ``from_train_context`` sets one,
            ``valid``.
        checkpoint_store: The store of the trainer's checkpoint files.
        process_config: The process of the run.
        logger: The logger of the run.
        train_config: The ``train`` block of the task.
        model_type: The kind of model the run trains.
        n_epochs: The epoch budget of the run.
        equilibrium_closures: The closure configs by population, or None.
        population: The population that a closure task trains. None
            otherwise.
        curriculum_config: The solver curriculum, or None.
        launch: The ``launch`` config.
        precision: The ``precision`` config.
        runtime_logging: The ``runtime_logging`` config.
        plot_dir: The directory of the training snapshots. None disables the snapshots.
        visualization: The ``plots.training`` config. None means no snapshots.
        plot_backend: The ``plots.backend`` library that draws the snapshots.
        results_dir: Where the validation by dataset of a mixture is written.
        compile: True if the run compiles the model.
        default_pred_length: The rollout horizon of the train dataset, in steps.
        synthetic_stream: The schedule of a synthetic-equilibrium run.
        pretrained: The checkpoint that the trained component starts from (``weights``).
            None when the run names none.
        case_models: The model that each case of a mixture runs.
    """

    train_loader: SupervisedDataLoader
    eval_loaders: dict[str, SupervisedDataLoader]
    checkpoint_store: CheckpointStore
    process_config: ProcessConfig
    logger: NeurdeProcessLog | LoggerClass
    train_config: TrainerTrainConfig
    model_type: ModelType
    n_epochs: int
    equilibrium_closures: Mapping[str, ClosureConfig] | None
    population: str | None
    curriculum_config: CurriculumConfig | None
    launch: LaunchConfig
    precision: PrecisionConfig
    runtime_logging: RuntimeLoggingConfig
    plot_dir: Path | None
    # ``plots.training``: periodic pred/target/error snapshots, absent = none.
    visualization: PlotTrainingConfig | None
    # The ``plots.backend`` library that draws them.
    plot_backend: Backend
    # Where a mixture's validation by dataset is written.
    results_dir: Path
    compile: bool
    default_pred_length: int
    synthetic_stream: SyntheticStreamSchedule
    # The checkpoint the trained component starts from (``weights``), if the run names one.
    pretrained: Path | None
    case_models: CaseModels = field(default_factory=CaseModels)

    @classmethod
    def from_train_context(
        cls,
        ctx: TrainRunContext,
        *,
        train_loader: SupervisedDataLoader,
        valid_loader: SupervisedDataLoader,
        checkpoint_store: CheckpointStore,
        logger: NeurdeProcessLog | LoggerClass,
        compile: bool,
        case_models: CaseModels,
    ) -> TrainerDeps:
        """
        Build the dependencies from a run context and the objects built from it.

        Args:
            ctx: The facts of the run.
            train_loader: The loader of the train split.
            valid_loader: The loader of the validation split.
            checkpoint_store: The store of the trainer's checkpoint files.
            logger: The logger of the run.
            compile: True if the run compiles the model.
            case_models: The model that each case of a mixture runs.

        Returns:
            The dependencies.
        """
        n_epochs, curriculum_config = resolve_training_loop_budget(
            model_type=ctx.model_type,
            train_config=ctx.train_config,
        )
        loop = ctx.train_config.loop
        max_steps = loop.max_steps if loop is not None else None
        dataset = train_loader.dataset
        default_pred_length = dataset.pred_length
        synthetic_stream = SyntheticStreamSchedule.from_dataset(
            dataset, max_steps=max_steps
        )
        return cls(
            train_loader=train_loader,
            eval_loaders={"valid": valid_loader},
            checkpoint_store=checkpoint_store,
            process_config=ctx.process_config,
            logger=logger,
            train_config=ctx.train_config,
            model_type=ctx.model_type,
            n_epochs=n_epochs,
            equilibrium_closures=ctx.run_cfg.equilibrium_closures,
            population=ctx.population,
            curriculum_config=curriculum_config,
            launch=ctx.run_cfg.launch,
            precision=ctx.run_cfg.precision,
            runtime_logging=ctx.run_cfg.runtime_logging,
            plot_dir=ctx.plot_dir,
            visualization=ctx.run_cfg.plots.training,
            plot_backend=get_backend(
                ctx.run_cfg.plots.backend, ctx.run_cfg.plots.output
            ),
            results_dir=ctx.results_dir,
            compile=compile,
            case_models=case_models,
            default_pred_length=default_pred_length,
            synthetic_stream=synthetic_stream,
            pretrained=ctx.run_cfg.weights.get(ctx.weights_name),
        )


__all__ = [
    "ModelType",
    "TrainerDeps",
    "resolve_training_loop_budget",
]
