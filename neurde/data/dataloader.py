# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Build the loader of a split, check that it is not empty and log it.

``neurde.data.loading`` calls :func:`load_split` for each split of a run, and the
training code rebuilds loaders with :func:`rebuilt_dataloader`. It is separate from
``sample.py`` and ``sampling.py`` because only it joins the loader class, the index
samplers and the dataset protocols.
"""

from __future__ import annotations

import multiprocessing as mp

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset

from neurde.data.protocols import (
    GeneratedDataset,
    RolloutFileDataset,
    SizedTrainingDataset,
    SupervisedTrainingDataset,
)
from neurde.data.rollout.dataset import NeurdeDataset
from neurde.data.rollout.mixture import MixtureDataset
from neurde.data.sample import (
    ResidentSplit,
    SupervisedDataLoader,
    collate_supervised_samples,
)
from neurde.data.sampling import sampler_for
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.process import ProcessConfig

type DataRange = tuple[float, float]

logger = NeurdeProcessLog(__name__)

_GIB = 2**30


def _worker_context(
    dataset: SupervisedTrainingDataset,
    num_workers: int,
    process_config: ProcessConfig,
) -> mp.context.BaseContext | None:
    """Return a spawn context for workers that generate samples on a GPU."""
    if num_workers <= 0 or process_config.device.type == "cpu":
        return None
    return mp.get_context("spawn") if isinstance(dataset, GeneratedDataset) else None


def _use_pin_memory(
    dataset: SupervisedTrainingDataset,
    process_config: ProcessConfig,
) -> bool:
    # Host→device pin is useless (and brittle) when the loader already yields
    # CUDA tensors from on-device generation.
    if isinstance(dataset, GeneratedDataset) and dataset.device.type == "cuda":
        return False
    return process_config.device.type != "cpu"


def resident_split(
    dataset: SupervisedTrainingDataset,
    device: torch.device,
    budget_bytes: int,
    reuse: ResidentSplit | None = None,
) -> ResidentSplit | None:
    """
    Hold a split whole on a device when it fits a byte budget.

    The function holds a split when three conditions hold. The dataset is a
    ``NeurdeDataset``, or a mixture of them, which it holds case by case. Its samples are the same on every read, which a train split with
    an augmentation fails. The samples take no more than ``budget_bytes``, where their
    size is the first sample's ``nbytes`` times the dataset length. The function logs
    why it does not hold a split that is too large.

    Args:
        dataset: Split to hold.
        device: Device that holds the collated samples.
        budget_bytes: Most bytes the split may take. A value of 0 or less turns holding
            off.
        reuse: Resident split of an earlier call. The function returns it while it still
            holds ``dataset``.

    Returns:
        The resident split, or ``None`` when the split is not held.
    """
    if budget_bytes <= 0 or not isinstance(dataset, NeurdeDataset | MixtureDataset):
        return None
    held = dataset.members if isinstance(dataset, MixtureDataset) else (dataset,)
    parts = [part for part in held if isinstance(part, NeurdeDataset)]
    if len(parts) != len(held) or any(part.transform is not None for part in parts):
        return None
    if reuse is not None and reuse.holds(dataset):
        return reuse
    size = sum(part[0].nbytes * len(part) for part in parts)
    if size > budget_bytes:
        logger.info(
            "Split of %d samples (pred_length %d) is read from its file each step: "
            "%.2f GiB does not fit the %.2f GiB a split may hold on the device "
            "(launch.resident_data_gib)",
            len(dataset),
            dataset.pred_length,
            size / _GIB,
            budget_bytes / _GIB,
        )
        return None
    split = ResidentSplit(dataset, device, parts)
    logger.info(
        "Split of %d samples (pred_length %d) held on %s: %.2f GiB",
        len(dataset),
        dataset.pred_length,
        device,
        size / _GIB,
    )
    return split


def get_dataloader(
    dataset: SupervisedTrainingDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    process_config: ProcessConfig,
    num_prefetch: int = 2,
    *,
    resident_bytes: int = 0,
    reuse_resident: ResidentSplit | None = None,
    resume_skip_batches: int = 0,
    resume_epoch: int | None = None,
) -> SupervisedDataLoader:
    """
    Build the loader of a dataset with its sampler and its workers.

    A train split fills its last batch from the indices it already drew, so no batch is
    short. The trainer gives those places weight 0 in the loss, so no sample is left out
    and none weighs twice. A split that generates its samples on
    a GPU gets spawned workers and no pinned memory.

    Args:
        dataset: Map-style or iterable training dataset.
        batch_size: Samples in each batch of this process.
        shuffle: Whether the loader draws the samples in random order. An iterable
            dataset ignores it.
        num_workers: Loader worker processes. A value of 0 loads in the main process.
        process_config: Rank, world size and device of this process.
        num_prefetch: Batches that each worker prefetches. It applies when
            ``num_workers`` is above 0.
        resident_bytes: Most bytes one split may take when held on the device, as in
            :func:`resident_split`. The default 0 holds none.
        reuse_resident: Resident split of the loader this one replaces.
        resume_skip_batches: Batches that a resumed train split skips in
            ``resume_epoch``.
        resume_epoch: Epoch in which the skip applies. ``None`` turns the skip off.

    Returns:
        The loader, with ``resident_bytes`` and ``resident`` set.

    Raises:
        TypeError: If ``dataset`` is not a torch ``Dataset``.
    """
    if not isinstance(dataset, Dataset):
        raise TypeError(f"{type(dataset).__name__} is not a torch Dataset.")

    sampler = None
    loader_shuffle: bool | None = None
    if not isinstance(dataset, IterableDataset):
        assert isinstance(dataset, SizedTrainingDataset)
        sampler = sampler_for(
            dataset,
            process_config,
            batch_size,
            shuffle,
            resume_skip_batches=resume_skip_batches,
            resume_epoch=resume_epoch,
        )
        loader_shuffle = shuffle if sampler is None else None

    loader = SupervisedDataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=loader_shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=_use_pin_memory(dataset, process_config),
        persistent_workers=num_workers > 0,
        collate_fn=collate_supervised_samples,
        prefetch_factor=num_prefetch if num_workers > 0 else None,
        multiprocessing_context=_worker_context(dataset, num_workers, process_config),
    )
    loader.resident_bytes = resident_bytes
    loader.resident = resident_split(
        dataset, process_config.device, resident_bytes, reuse_resident
    )
    return loader


def rebuilt_dataloader(
    loader: SupervisedDataLoader,
    *,
    process_config: ProcessConfig,
    shuffle: bool,
    batch_size: int | None = None,
) -> SupervisedDataLoader:
    """
    Rebuild a loader around its dataset with the same workers and prefetch.

    A change of the dataset horizon or of the batch size needs a rebuilt loader. A
    resumed run rebuilds its loader too. The new loader reuses the resident split of
    ``loader`` while that split still holds the dataset.

    Args:
        loader: Loader to copy the dataset, the workers, the prefetch and the resident
            budget from.
        process_config: Rank, world size and device of this process.
        shuffle: Whether the new loader draws the samples in random order.
        batch_size: Samples in each batch. ``None`` keeps the batch size of ``loader``.

    Returns:
        The new loader.
    """
    return get_dataloader(
        loader.dataset,
        batch_size=loader.batch_size if batch_size is None else batch_size,
        shuffle=shuffle,
        num_workers=loader.num_workers,
        process_config=process_config,
        num_prefetch=2 if loader.prefetch_factor is None else loader.prefetch_factor,
        resident_bytes=loader.resident_bytes,
        reuse_resident=loader.resident,
    )


def _format_split_range(data_range: DataRange | np.ndarray | None) -> str:
    if data_range is None:
        return "all"
    lo, hi = float(data_range[0]), float(data_range[1])
    return f"[{lo:.2f}, {hi:.2f})"


def _dataset_context(
    *,
    name: str,
    case_id: str,
    data_range: DataRange | np.ndarray | None,
    dataset: SupervisedTrainingDataset,
) -> str:
    path = dataset.file_path if isinstance(dataset, RolloutFileDataset) else None
    return (
        f"split={name} range={_format_split_range(data_range)} "
        f"case={case_id} "
        f"pred_length={dataset.pred_length} "
        f"temporal={dataset.is_temporal} "
        f"path={path}"
    )


def _validate_nonempty_dataset(
    *,
    name: str,
    case_id: str,
    data_range: DataRange | np.ndarray | None,
    dataset: SizedTrainingDataset,
) -> None:
    if len(dataset) > 0:
        return
    raise ValueError(
        "Dataset split has no samples: "
        + _dataset_context(
            name=name,
            case_id=case_id,
            data_range=data_range,
            dataset=dataset,
        )
        + ". Use a longer rollout, adjust data_split, or choose a different "
        "data tier/path."
    )


def _validate_a_batch_fits(
    *,
    name: str,
    case_id: str,
    data_range: DataRange | np.ndarray | None,
    dataset: SizedTrainingDataset,
    batch_size: int,
) -> None:
    if not dataset.is_train or len(dataset) >= batch_size:
        return
    raise ValueError(
        "The train split holds fewer samples than one batch, so a batch would repeat "
        "samples: "
        + _dataset_context(
            name=name,
            case_id=case_id,
            data_range=data_range,
            dataset=dataset,
        )
        + f" samples={len(dataset)} batch_size={batch_size}. Reduce batch_size, "
        "use a longer rollout, or adjust data_split."
    )


def _log_loaded_dataset(
    logger: NeurdeProcessLog,
    *,
    name: str,
    case_id: str,
    data_range: DataRange | np.ndarray | None,
    dataset: SupervisedTrainingDataset,
    loader: SupervisedDataLoader,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    process_config: ProcessConfig,
) -> None:
    if isinstance(dataset, SizedTrainingDataset):
        sample_count = len(dataset)
        batch_count = len(loader)
    else:
        sample_count = batch_count = "stream"
    logger.info(
        "Loaded %s data | case=%s split=%s "
        "samples=%s batch_size=%d batches=%s workers=%d shuffle=%s "
        "distributed=%s resident=%s pred_length=%s temporal=%s path=%s",
        name,
        case_id,
        _format_split_range(data_range),
        sample_count,
        batch_size,
        batch_count,
        num_workers,
        shuffle,
        process_config.is_distributed,
        loader.resident is not None,
        dataset.pred_length,
        dataset.is_temporal,
        dataset.file_path if isinstance(dataset, RolloutFileDataset) else None,
    )


def rank_batch_size(batch_size: int, process_config: ProcessConfig) -> int:
    """
    Split a batch size over the ranks of the run.

    The batch size is global, and the ranks split it.

    Args:
        batch_size: Samples in a batch over all ranks.
        process_config: Process whose ``world_size`` divides the batch.

    Returns:
        The samples that each rank loads in a batch.

    Raises:
        ValueError: If the batch size is not a multiple of the world size.
    """
    if batch_size % process_config.world_size:
        raise ValueError(
            f"batch_size={batch_size} must be a multiple of the world size "
            f"({process_config.world_size}): the ranks split the global batch."
        )
    return batch_size // process_config.world_size


def load_split(
    dataset: SupervisedTrainingDataset,
    *,
    name: str,
    case_id: str,
    data_range: DataRange | np.ndarray | None,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    num_prefetch: int,
    process_config: ProcessConfig,
    logger: NeurdeProcessLog,
    resident_bytes: int = 0,
) -> SupervisedDataLoader:
    """
    Build the loader of one split, check that it has samples and log it.

    A stream has no length, so the function does not check it. A sized split with no
    samples raises ``ValueError``. So does a train split with fewer samples than one
    batch. The
    message names the split, the range, the case and the file. The split is held on the
    device when it takes no more than ``resident_bytes`` (:func:`resident_split`).

    Args:
        dataset: Dataset of the split.
        name: Name of the split, used in the messages and in the log line.
        case_id: Identifier of the case, used in the messages and in the log line.
        data_range: Start and stop fractions of the rollout that the split reads.
            ``None`` means all.
        batch_size: Samples in a batch of this rank.
        shuffle: Whether the loader draws the samples in random order.
        num_workers: Loader worker processes.
        num_prefetch: Batches that each worker prefetches.
        process_config: Rank, world size and device of this process.
        logger: Logger that receives the line about the loaded split.
        resident_bytes: Most bytes the split may take when held on the device. The
            default 0 holds none.

    Returns:
        The loader of the split.
    """
    sized = isinstance(dataset, SizedTrainingDataset)
    if sized:
        _validate_nonempty_dataset(
            name=name, case_id=case_id, data_range=data_range, dataset=dataset
        )
        _validate_a_batch_fits(
            name=name,
            case_id=case_id,
            data_range=data_range,
            dataset=dataset,
            batch_size=batch_size,
        )
    loader = get_dataloader(
        dataset,
        batch_size,
        shuffle,
        num_workers,
        process_config,
        num_prefetch=num_prefetch,
        resident_bytes=resident_bytes,
    )
    _log_loaded_dataset(
        logger,
        name=name,
        case_id=case_id,
        data_range=data_range,
        dataset=dataset,
        loader=loader,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        process_config=process_config,
    )
    return loader
