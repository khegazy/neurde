# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Write synthetic samples to a grouped rollout file.

``export_synthetic_equilibrium`` writes the samples of a dataset, and
``export_synthetic_panel`` writes the validation panel of a synthetic pretraining run.
Each sample becomes one frame of the file.

It is separate from ``dataset.py`` because it depends on the io writers and the run
config, which the dataset does not import. The package ``__init__`` re-exports it, and
``neurde.apps.check`` calls it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from neurde.config.common.rollout_backends import PersistentRolloutBackend
from neurde.config.components.training import SYNTHETIC_DATA_TYPE
from neurde.config.run_models import NeurdeRunConfig
from neurde.config.task_models import TrainComponentTaskConfig, task_label
from neurde.data.dataset_kwargs import enrich_dataset_kwargs
from neurde.data.sample import SupervisedSample
from neurde.io.rollout.layout import TIME_KEYS, discretization_for_rollout_export
from neurde.io.rollout.write import (
    resolve_configured_rollout_backend,
    write_grouped_rollout_file,
)
from neurde.logging import NeurdeProcessLog
from neurde.utils.tensor import tensor_to_numpy

from .dataset import SyntheticEquilibriumDataset


def _as_rollout_frame(tensor: torch.Tensor) -> np.ndarray:
    """``(C, *spatial) -> (1, C, 1, *spatial)`` for grouped time stacking."""
    arr = tensor_to_numpy(tensor)
    return np.expand_dims(np.expand_dims(arr, axis=0), axis=2)


def _stack_observables(
    samples: list[SupervisedSample],
    keys: list[str],
) -> dict[str, np.ndarray]:
    stacked: dict[str, list[np.ndarray]] = {key: [] for key in keys}
    for sample in samples:
        for key in keys:
            if key not in sample.input.observables:
                continue
            stacked[key].append(_as_rollout_frame(sample.input.observables[key]))
    return {
        key: np.concatenate(values, axis=2) for key, values in stacked.items() if values
    }


def _stack_dists(
    samples: list[SupervisedSample],
    *,
    side: str,
) -> dict[str, np.ndarray]:
    if side not in ("input", "target"):
        raise ValueError(f"side must be 'input' or 'target', got {side!r}.")
    keys: set[str] = set()
    for sample in samples:
        buckets = sample.input if side == "input" else sample.target
        keys.update(buckets.dists.keys())

    stacked: dict[str, list[np.ndarray]] = {key: [] for key in keys}
    for sample in samples:
        dists = sample.input.dists if side == "input" else sample.target.dists
        for key, value in dists.items():
            stacked[key].append(_as_rollout_frame(value))
    return {key: np.concatenate(values, axis=2) for key, values in stacked.items()}


def export_synthetic_equilibrium(
    dataset: SyntheticEquilibriumDataset,
    output_path: Path,
    *,
    backend: PersistentRolloutBackend = "hdf5",
    num_samples: int | None = None,
) -> Path:
    """
    Write the first samples of a synthetic dataset to a grouped rollout file.

    The observables come from the input of each sample. The populations come from the
    input and the target. The clock arrays hold zeros and the frame index. When the
    reference closure states the edge of its states, the file also holds each cell's
    ``edge_ratio``, which is below 1 for a state that has an equilibrium on the lattice.

    Args:
        dataset: The dataset to read.
        output_path: Path of the file.
        backend: The rollout backend of the file.
        num_samples: Number of samples to write. None, or a number above the length of
            the dataset, writes all of them.

    Returns:
        The path of the written file.
    """
    count = min(num_samples or len(dataset), len(dataset))
    samples = [dataset[idx] for idx in range(count)]

    observable_keys = sorted(
        {
            key
            for sample in samples
            for key in sample.input.observables
            if key not in TIME_KEYS
        }
    )
    observables = _stack_observables(samples, observable_keys)
    try:
        ratios = dataset.edge_ratios(
            {
                key: torch.stack([sample.input.observables[key] for sample in samples])
                for key in observable_keys
            }
        )
    except NotImplementedError:
        pass
    else:
        observables["edge_ratio"] = np.moveaxis(tensor_to_numpy(ratios), 0, 1)[None]
    dists = {
        **_stack_dists(samples, side="input"),
        **_stack_dists(samples, side="target"),
    }

    return write_grouped_rollout_file(
        output_path,
        backend=backend,
        discretization=discretization_for_rollout_export(dataset.spatial_shape, count),
        observables=observables,
        dists=dists,
        time=np.zeros(count, dtype=np.float64),
        time_convection=np.zeros(count, dtype=np.float64),
        time_index=np.arange(count, dtype=np.int64),
    )


def export_synthetic_panel(
    run_cfg: NeurdeRunConfig, output_path: Path, *, logger: NeurdeProcessLog
) -> Path:
    """
    Write the validation panel of a synthetic pretraining run to a rollout file.

    The file is a grouped rollout of ``valid_num_samples`` frames. The backend follows
    the file suffix when ``io.backend`` is ``auto``. The samples are the ones the run
    validates on, drawn from its own sampling profile and seed on the CPU. So the file
    shows the states that a closure trains on, and
    ``scripts/calibrate_synthetic_sampling.py`` can read their marginals.

    Args:
        run_cfg: The composed run. Its task must be ``train_component`` of a closure, with synthetic data.
        output_path: Path of the file.
        logger: The logger of the run.

    Returns:
        The path of the written file.

    Raises:
        ValueError: If the task of the run does not train a closure on synthetic data.
    """
    task = run_cfg.task
    if not (
        isinstance(task, TrainComponentTaskConfig)
        and task.target == "closure"
        and task.train.dataset.data_type == SYNTHETIC_DATA_TYPE
    ):
        raise ValueError(
            "a synthetic panel belongs to task=train_component task.target=closure with "
            f"recipe=synthetic; this run is {task_label(task)}"
        )
    kwargs = enrich_dataset_kwargs(run_cfg, task.train.dataset)
    batch_size = kwargs.pop("batch_size", 32)
    valid_num_samples = kwargs.pop("valid_num_samples")
    kwargs.pop("dataset_size", None)
    kwargs.pop("generation_device", None)
    kwargs.pop("data_type")
    panel = SyntheticEquilibriumDataset.validation_panel(
        valid_num_samples=valid_num_samples,
        batch_size=batch_size,
        model_type="learned_closure",
        dtype=run_cfg.precision.torch_dtype,
        device="cpu",
        logger=logger,
        **kwargs,
    )
    return export_synthetic_equilibrium(
        panel,
        output_path,
        backend=resolve_configured_rollout_backend(run_cfg.io, hint_path=output_path),
    )
