# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The training snapshots: plots of the fields of the model on the validation set.

``TrainingSnapshots`` plots the fields every ``step_every_n`` steps. The variables and
the cadence come from ``plots.training``.

It is a separate file from ``train.py`` so that the trainer holds one ``snapshots``
member and the visualization wiring stays out of the training loop.
"""

from __future__ import annotations

from pathlib import Path

from neurde.config.components.plots import PlotTrainingConfig
from neurde.data.protocols import SupervisedTrainingDataset
from neurde.data.rollout.equilibrium_reconstruction import (
    EquilibriumReconstructor,
)
from neurde.logging import NeurdeProcessLog
from neurde.logging.experiment import LoggerClass
from neurde.training.deps import ModelType
from neurde.utils.cadence import should_log_every_n_step
from neurde.viz.figures.backends.base import Backend
from neurde.viz.figures.evaluation import PlotModel
from neurde.viz.figures.training import (
    default_training_viz_variables,
    log_training_snapshots,
    resolve_visualization_step_every_n,
    resolve_visualization_variables,
)


class TrainingSnapshots:
    """
    The plots of the fields of the model on the validation set.

    The class plots every ``step_every_n`` steps.

    Args:
        config: The ``plots.training`` config. None disables the snapshots.
        backend: The plot backend that draws them.
        plot_dir: The directory that receives them. None disables the snapshots.
        logging_step_every_n: The interval in steps that applies when the config sets no
            ``step_every_n``. It is the cadence of ``runtime_logging.every_n``.
        model_type: The kind of model the run trains.
        logger: The logger of the run.

    Attributes:
        config: The ``plots.training`` config.
        backend: The plot backend.
        plot_dir: The directory that receives the snapshots.
        model_type: The kind of model the run trains.
        logger: The logger of the run.
        step_every_n: The interval in steps, or None when the snapshots are off.
    """

    def __init__(
        self,
        config: PlotTrainingConfig | None,
        *,
        backend: Backend,
        plot_dir: Path | None,
        logging_step_every_n: int,
        model_type: ModelType,
        logger: NeurdeProcessLog | LoggerClass,
    ) -> None:
        self.config = config
        self.backend = backend
        self.plot_dir = plot_dir
        self.model_type = model_type
        self.logger = logger
        self.step_every_n = resolve_visualization_step_every_n(
            config, logging_step_every_n=logging_step_every_n
        )

    def due(self, global_step: int) -> bool:
        """
        Tell whether a snapshot is due at a global step.

        Args:
            global_step: The global step that finished.

        Returns:
            True if the interval is positive and the step is a multiple of it.
        """
        if self.step_every_n is None or self.step_every_n <= 0:
            return False
        return should_log_every_n_step(global_step, self.step_every_n)

    def log(
        self,
        model: PlotModel,
        *,
        train_dataset: SupervisedTrainingDataset,
        valid_dataset: SupervisedTrainingDataset,
        global_step: int,
        reconstructor: EquilibriumReconstructor | None,
    ) -> None:
        """
        Write the snapshots of a model.

        The method writes nothing when the config is missing or disabled, when there is
        no plot directory or when no variable resolves.

        Args:
            model: The unwrapped core of the model, not a DDP wrapper.
            train_dataset: The train dataset. It supplies the default variables.
            valid_dataset: The validation dataset that the plots show.
            global_step: The global step of the snapshot.
            reconstructor: Completes a sample with its equilibrium, or None for a
                complete sample.
        """
        viz = self.config
        if viz is None or not viz.enabled or self.plot_dir is None:
            return
        variables = resolve_visualization_variables(
            viz,
            default_variables=default_training_viz_variables(
                train_dataset, model_type=self.model_type
            ),
        )
        if not variables:
            return
        log_training_snapshots(
            model=model,
            valid_dataset=valid_dataset,
            visualization_config=viz,
            backend=self.backend,
            plot_dir=self.plot_dir,
            global_step=global_step,
            variables=variables,
            logger=self.logger,
            reconstructor=reconstructor,
        )
