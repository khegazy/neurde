# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The validation of a training run on its cadence: its loaders and its scoring.

``Validation`` holds the ``valid`` and ``test`` loaders of the run, rebuilds them at
``launch.eval_batch_size`` and scores each. A mixture is scored on each dataset and
pooled.

It is a separate file from ``train.py`` and from ``neurde.evaluation``, which scores a
finished model. It owns the loaders, and a run repeats its scoring on the cadence.
"""

from __future__ import annotations

import time
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from neurde.data.dataloader import SupervisedDataLoader, rebuilt_dataloader
from neurde.data.rollout.equilibrium_reconstruction import EquilibriumReconstructor
from neurde.data.sampling import MixtureEvalSampler
from neurde.evaluation import Metrics
from neurde.evaluation.evaluate import evaluate_groups
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.process import ProcessConfig
from neurde.simulation.access import acts_on_clock
from neurde.training.case_models import CaseModels
from neurde.training.per_dataset import append_rows, pooled, short_labels

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel


class Validation:
    """
    The loaders that a run validates on and the scoring of them.

    The loaders are ``valid``, and ``test`` when the run has one. A loader over a
    mixture of datasets is scored on each of them and pooled. The pool is the one number
    that a checkpoint and a scheduler read.

    Args:
        loaders: The loaders by label.
        batch_size: The ``launch.eval_batch_size``. None keeps the batch size of each
            loader.
        loss_fxn: The loss that scores the samples.
        reconstructor: Completes a sample with its equilibrium, or None for a complete
            sample.
        process_config: The process of the run.
        results_dir: The directory of the by-dataset CSV files.
        logger: The logger of the run.

    Attributes:
        loaders: The loaders by label.
        batch_size: The ``launch.eval_batch_size``, or None.
        loss_fxn: The loss that scores the samples.
        reconstructor: Completes a sample with its equilibrium, or None.
        case_models: The model that each case of a mixture runs.
        process_config: The process of the run.
        results_dir: The directory of the by-dataset CSV files.
        logger: The logger of the run.
    """

    def __init__(
        self,
        loaders: dict[str, SupervisedDataLoader],
        *,
        batch_size: int | None,
        loss_fxn: Metrics,
        reconstructor: EquilibriumReconstructor | None,
        case_models: CaseModels,
        process_config: ProcessConfig,
        results_dir: Path,
        logger: NeurdeProcessLog,
    ) -> None:
        self.loaders = loaders
        self.batch_size = batch_size
        self.loss_fxn = loss_fxn
        self.reconstructor = reconstructor
        self.case_models = case_models
        self.process_config = process_config
        self.results_dir = results_dir
        self.logger = logger

    def resize(self, model: DistributedNeurdeModel) -> None:
        """
        Rebuild the loaders at ``launch.eval_batch_size``.

        With no setting, the loaders keep the batch size of the train loader. A run that
        acts on the clock takes one sample at a time, whatever the setting. The
        ``dataset.batch_size`` of the eval recipe does not apply here, because it is for
        ``eval_*`` tasks only.

        Args:
            model: The model of the run.
        """
        batch_size = 1 if acts_on_clock(model) else self.batch_size
        if batch_size is None:
            return
        for label, loader in self.loaders.items():
            current = loader.batch_size
            if batch_size == current:
                continue
            self.loaders[label] = rebuilt_dataloader(
                loader,
                process_config=self.process_config,
                shuffle=False,
                batch_size=batch_size,
            )
            if self.process_config.is_master:
                self.logger.info(
                    "Mid-train %s batch_size %s -> %s (launch.eval_batch_size)",
                    label,
                    current,
                    batch_size,
                )

    def run(
        self, model: DistributedNeurdeModel, *, global_step: int
    ) -> tuple[dict[str, Any], float, float]:
        """
        Score every loader.

        Args:
            model: The model of the run.
            global_step: The global step of the validation. It labels the CSV rows.

        Returns:
            The results by label, the loss of the ``valid`` loader and the wall time in
            seconds. A mixture loader also gives one result for each dataset, under
            ``<label>/<dataset>``.
        """
        torch.cuda.empty_cache()
        results: dict[str, Any] = {}
        t0 = time.perf_counter()
        for label, loader in self.loaders.items():
            by_group = evaluate_groups(
                model,
                loader,
                None,
                loss_fxn=self.loss_fxn,
                process_config=self.process_config,
                equilibrium_reconstructor=self.reconstructor,
                model_of=partial(self.case_models.of, model),
            )
            sampler = loader.sampler
            if not isinstance(sampler, MixtureEvalSampler):
                (results[label],) = by_group.values()
                continue
            names = dict(zip(by_group, short_labels(sampler.labels), strict=True))
            samples = {names[g]: sampler.samples[g] for g in by_group}
            by_name = {names[g]: group for g, group in by_group.items()}
            results[label] = pooled(by_name, samples)
            results |= {f"{label}/{name}": values for name, values in by_name.items()}
            if self.process_config.is_master:
                append_rows(
                    self.results_dir / f"{label}_by_dataset.csv",
                    global_step,
                    by_name,
                    samples,
                )
        wall_time = time.perf_counter() - t0
        if self.process_config.is_master:
            self.logger.debug(
                "Validation time %.6fs at step %s", wall_time, global_step
            )
        return results, float(results["valid"]["loss"].item()), wall_time
