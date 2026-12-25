# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Load the splits of a training dataset, the windows of a forecast, and their metadata.

``get_data`` builds the train, valid and test splits of a rollout, of a mixture of
rollouts, or of the synthetic equilibrium stream. ``get_forecast`` builds the initial
states and targets of the forecast windows. Both return the metadata that a model needs.

It is separate from ``dataloader.py`` and ``rollout/factory.py`` because it chooses
between the kinds of dataset. They build one loader or one dataset.
``neurde.training.build`` and ``neurde.evaluation.eval_context`` import it.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from neurde.config.common.discretization import (
    DiscretizationConfig,
    resolve_discretization,
)
from neurde.config.components.evaluation import ForecastConfig
from neurde.config.components.training import SYNTHETIC_DATA_TYPE
from neurde.data.dataloader import DataRange, load_split, rank_batch_size
from neurde.data.protocols import (
    RolloutFileDataset,
    SupervisedTrainingDataset,
)
from neurde.data.rollout.dataset import NeurdeDataset
from neurde.data.rollout.equilibrium_reconstruction import (
    EquilibriumReconstructor,
)
from neurde.data.rollout.factory import get_dataset
from neurde.data.rollout.mixture import MixtureDataset
from neurde.data.sample import (
    ForecastEvalBatch,
    ForecastEvalEntry,
    HorizonTargets,
    PhysicsBuckets,
    SupervisedDataLoader,
    SupervisedSample,
)
from neurde.data.synthetic.dataset import (
    SyntheticEquilibriumDataset,
)
from neurde.data.synthetic.streaming import (
    SyntheticEquilibriumStreamDataset,
)
from neurde.grid import SpatialGrid, TimeAxis
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.process import ProcessConfig
from neurde.utils.fs import PathLike
from neurde.utils.tensor import unsqueeze_batch_dim

type DataSplitFractions = Sequence[float] | None
type SplitLoaderPair = tuple[SupervisedTrainingDataset, SupervisedDataLoader]

# The keys of an eval dataset block that cut loader batches and splits, which a forecast
# of single samples does not read.
_LOADER_KEYS = ("pred_length", "batch_size", "data_split", "shuffle")


@dataclass(frozen=True)
class DatasetMetadata:
    """
    What a model built from a dataset needs to know about it.

    Args:
        units: The units of the dataset (``dataset.units``). The ``system`` key names
            the unit system.
        characteristic_scales: Characteristic scale of each quantity, or None when the
            dataset records none.
        model_discretization: The discretization of the model. None when the dataset
            records none.
        data_discretization: The discretization of the data. None when the dataset
            records none.
        dataset_path: The rollout file the dataset reads. None for generated samples.
        recorded_observables: The observables that every sample carries. None for
            generated samples, which take whatever the model asks for.
    """

    units: dict[str, Any]
    characteristic_scales: dict[str, float] | None
    model_discretization: DiscretizationConfig | None
    data_discretization: DiscretizationConfig | None
    dataset_path: Path | None
    recorded_observables: frozenset[str] | None


@dataclass(frozen=True)
class TrainingData:
    """
    The loaded splits and the metadata of the data.

    Args:
        metadata: The metadata of the data. The first split gives it.
        splits: The dataset and loader of each split, by split name in loading order.
    """

    metadata: DatasetMetadata
    splits: dict[str, SplitLoaderPair]


@dataclass(frozen=True)
class ForecastData:
    """
    The forecast windows to roll out and the metadata of the data.

    Args:
        metadata: The metadata of the data.
        forecasts: One entry for each start index of the forecast windows.
        reconstructor: Rebuilds the equilibria that the windows left out. None if they
            left none.
    """

    metadata: DatasetMetadata
    forecasts: list[ForecastEvalEntry]
    reconstructor: EquilibriumReconstructor | None


def get_data_ranges(
    data_split: DataSplitFractions,
) -> np.ndarray | None:
    """
    Map fractional ``[train, valid, test]`` shares to half-open intervals.

    The entries of ``data_split`` are fractions of the full dataset. For example,
    ``[0.7, 0.15, 0.15]`` gives ``[[0, 0.7], [0.7, 0.85], [0.85, 1.0]]``.

    Args:
        data_split: The fractions of the train, valid and test splits. None means no
            split.

    Returns:
        An array of shape ``(3, 2)`` with the ``[start, end)`` edges of each split in
        cumulative fraction space. None when ``data_split`` is None. The caller then
        uses the full ``[0, 1]`` range.

    Raises:
        ValueError: If ``data_split`` does not hold three fractions or they sum to more
            than 1.
    """
    if data_split is None:
        return None

    fractions = np.asarray(data_split, dtype=float)
    if fractions.shape != (3,):
        raise ValueError(
            f"data_split must hold three fractions [train, valid, test]; got {data_split!r}."
        )
    if fractions.sum() > 1.0:
        raise ValueError(
            f"data_split fractions must sum to at most 1; {data_split!r} sums to "
            f"{fractions.sum():.4g}."
        )
    ends = np.cumsum(fractions)
    starts = np.concatenate([[0.0], ends[:-1]])
    return np.column_stack([starts, ends])


def recorded_observables(dataset: SupervisedTrainingDataset) -> frozenset[str] | None:
    """
    List the observables that every sample of a dataset carries.

    A mixture carries what all its rollouts carry, because a batch is cut from one
    rollout.

    Args:
        dataset: The dataset that the model reads.

    Returns:
        The observable names, or None for a dataset that makes its samples.
    """
    if isinstance(dataset, MixtureDataset):
        members = [recorded_observables(member) for member in dataset.members]
        carried = [names for names in members if names is not None]
        return frozenset.intersection(*carried) if carried else None
    if isinstance(dataset, NeurdeDataset):
        return frozenset(dataset.input_observables or ())
    return None


def get_dataset_metadata(
    dataset: SupervisedTrainingDataset,
    model_disc_config: DiscretizationConfig | None,
) -> DatasetMetadata:
    """
    Collect the metadata that a model built from a dataset needs.

    The model uses one grid, and nothing resamples the data onto another. A model on
    other cells, spacing or step would carry scales that disagree with every number it
    reads. So the model grid must match the data grid in cell counts, spacing and time
    step. The number of steps the model runs can differ.

    Args:
        dataset: The dataset that the model reads.
        model_disc_config: The discretization the dataset block asks for the model. None
            takes the grid of the data.

    Returns:
        The units, the characteristic scales, the two grids and the rollout file of the
        dataset.

    Raises:
        ValueError: If ``model_disc_config`` asks for cells, spacing or time step that
            differ from those of the data.
    """
    data_disc = dataset.discretization
    if data_disc is None:
        model_disc = None
    else:
        model_disc = resolve_discretization(data_disc)
        if model_disc_config is not None:
            derived = DiscretizationConfig.derived(model_disc_config, data_disc)
            # A model is built for one grid and nothing resamples the data onto
            # another, so a model on other cells, spacing or step would be built with
            # scales that disagree with every number it reads. How many steps it runs
            # may differ.
            model_resolved = resolve_discretization(derived)
            model_grid = SpatialGrid.from_config(model_resolved)
            model_time = TimeAxis.from_config(model_resolved)
            data_grid = SpatialGrid.from_config(model_disc)
            data_time = TimeAxis.from_config(model_disc)
            # A data axis with no fixed step (a CFL-driven run) has none to match.
            step_differs = data_time.dt is not None and model_time.dt != data_time.dt
            if (model_grid.counts, model_grid.dx) != (
                data_grid.counts,
                data_grid.dx,
            ) or step_differs:
                raise ValueError(
                    "the dataset's model_discretization asks for a grid of "
                    f"{model_grid.counts} cells, dx={model_grid.dx}, "
                    f"dt={model_time.dt}, but the data is on {data_grid.counts} cells, "
                    f"dx={data_grid.dx}, dt={data_time.dt}; a model is built on the "
                    "grid of the data it reads, so leave model_discretization as "
                    "type: data"
                )
            model_disc = derived
    return DatasetMetadata(
        units=dataset.units,
        characteristic_scales=dataset.characteristic_scales,
        model_discretization=model_disc,
        data_discretization=data_disc,
        dataset_path=(
            dataset.file_path if isinstance(dataset, RolloutFileDataset) else None
        ),
        recorded_observables=recorded_observables(dataset),
    )


# **kwargs is the open Hydra dataset block, forwarded to the dataset constructors.
def get_training_data(
    case_id: str,
    model_type: str,
    data_root: PathLike,
    batch_size: int,
    is_train: bool,
    process_config: ProcessConfig,
    pred_length: int = 1,
    eval_pred_length: int | None = None,
    shuffle: bool = True,
    num_workers: int = 2,
    num_prefetch: int = 2,
    dtype: torch.dtype = torch.float64,
    subsets: str | Sequence[str] | None = None,
    data_split: DataSplitFractions = None,
    *,
    resident_bytes: int = 0,
    logger: NeurdeProcessLog,
    **kwargs: Any,  # noqa: ANN401
) -> TrainingData:
    """
    Build the dataset and loader of each split of a training dataset.

    Without ``data_split`` the function loads one split named ``all``. With it, the
    function loads ``train``, ``valid`` and ``test``. Only a split with ``train`` in its
    name is a training dataset when ``is_train`` is set. The dataset block can list more
    rollouts under ``mixture``. Each split then mixes the rollouts, and each rollout
    keeps the physics of its case.

    Args:
        case_id: Identifier of the case, used in messages and logs.
        model_type: Kind of model that the dataset feeds, for example ``solver``.
        data_root: Directory that holds the simulations (``paths.data_root``).
        batch_size: Samples in a batch over all ranks.
        is_train: Whether the data trains a model.
        process_config: Rank, world size and device of this process.
        pred_length: Horizon of the targets of the train split, in recorded frames after
            the input frame.
        eval_pred_length: Horizon of the other splits. None uses ``pred_length``.
        shuffle: Whether the loaders draw the samples in random order.
        num_workers: Loader worker processes.
        num_prefetch: Batches that each worker prefetches.
        dtype: Floating-point type of the samples.
        subsets: The split names that the call accepts. None accepts all.
        data_split: The fractions of the train, valid and test splits. None loads one
            split.
        resident_bytes: Most bytes that a split can take when held on the device. The
            default 0 holds none.
        logger: Logger of the run.
        **kwargs: The open Hydra dataset block, which the function forwards to the
            dataset constructors. It reads ``model_discretization``, ``mixture``,
            ``mixture_weights``, ``valid_samples_per_dataset``, ``simulation`` and
            ``physics_config`` itself.

    Returns:
        The splits, by name, and the metadata of the first.

    Raises:
        ValueError: If a split that the call loads is not among ``subsets``.
    """
    data_ranges = get_data_ranges(data_split)
    all_subset = ["train", "valid", "test"]
    if eval_pred_length is None:
        eval_pred_length = pred_length
    subset_names = [subsets] if isinstance(subsets, str) else subsets

    if data_ranges is None:
        loop_sets = ["all"]
        loop_ranges: list[DataRange | np.ndarray] = [(0.0, 1.0)]
    else:
        loop_sets = all_subset
        loop_ranges = list(data_ranges)
    if subset_names is not None:
        refused = [name for name in loop_sets if name not in subset_names]
        if refused:
            raise ValueError(
                f"the call accepts the splits {list(subset_names)}, but data_split "
                f"loads {loop_sets}: {refused} are not accepted"
            )
    model_discretization = kwargs.pop("model_discretization", None)
    # The run's rollout and any others mixed into every split of it, each with the physics
    # of the case that produced it.
    weights = kwargs.pop("mixture_weights", None)
    valid_samples = kwargs.pop("valid_samples_per_dataset", None)
    rollouts = [
        (kwargs.pop("simulation", None), {}, None),
        *(
            (
                m.simulation,
                {
                    name: block
                    for name, block in (
                        ("physics_config", m.physics_config),
                        ("lattice_config", m.lattice_config),
                    )
                    if block is not None
                },
                m.pred_length,
            )
            for m in kwargs.pop("mixture", ())
        ),
    ]
    dist_batch_size = rank_batch_size(batch_size, process_config)
    splits: dict[str, SplitLoaderPair] = {}
    metadata: DatasetMetadata | None = None
    for name, data_range in zip(loop_sets, loop_ranges, strict=True):
        members = [
            get_dataset(
                is_train=is_train and "train" in name.lower(),
                model_type=model_type,
                data_root=data_root,
                data_range=data_range,
                pred_length=horizon
                or (pred_length if "train" in name else eval_pred_length),
                dtype=dtype,
                **({} if simulation is None else {"simulation": simulation}),
                **(kwargs | case_blocks),
            )
            for simulation, case_blocks, horizon in rollouts
        ]
        # A simulation is filed as ``<group>/<case id>/<identity>``.
        dataset = (
            members[0]
            if len(members) == 1
            else MixtureDataset(
                members,
                [Path(simulation).parts[-2] for simulation, _, _ in rollouts],
                weights=weights,
                valid_samples=valid_samples,
            )
        )
        if len(members) > 1:
            logger.info(
                "Mixed %d rollouts into the %s split: %s",
                len(members),
                name,
                ", ".join(str(member.file_path) for member in members),
            )
        loader = load_split(
            dataset,
            name=name,
            case_id=case_id,
            data_range=data_range,
            batch_size=dist_batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            num_prefetch=num_prefetch,
            process_config=process_config,
            logger=logger,
            resident_bytes=resident_bytes,
        )
        # The first (train) dataset is the reference for the metadata.
        if metadata is None:
            metadata = get_dataset_metadata(dataset, model_discretization)
        splits[name] = (dataset, loader)

    assert metadata is not None
    return TrainingData(metadata=metadata, splits=splits)


# **kwargs is the open Hydra dataset block, forwarded to the dataset constructors.
def get_forecast(
    model_type: str,
    data_root: PathLike,
    forecast: ForecastConfig,
    dtype: torch.dtype = torch.float64,
    *,
    logger: NeurdeProcessLog,
    **kwargs: Any,  # noqa: ANN401
) -> ForecastData:
    """
    Load the initial states and targets of the windows of a forecast eval.

    A horizon past the end of the dataset has no target. The function warns, and the
    rollout for that horizon runs open-loop.

    Args:
        model_type: Kind of model that the dataset feeds, for example ``solver``.
        data_root: Directory that holds the simulations (``paths.data_root``).
        forecast: The forecast settings. Its ``times`` list the start indices and the
            horizons.
        dtype: Floating-point type of the samples.
        logger: Logger of the run.
        **kwargs: The open Hydra dataset block, which the function forwards to the
            dataset constructor. It drops ``pred_length``, ``batch_size``,
            ``data_split`` and ``shuffle``, which a forecast has no use for, and reads
            ``model_discretization`` itself.

    Returns:
        One entry for each start index, with its initial state, its targets and its
        horizons, and the metadata of the data.

    Raises:
        IndexError: If a start index lies outside the dataset.
    """
    # Sort forecast input
    forecast_times: dict[int, list[int]] = {}
    for window in forecast.times:
        for start in window.start:
            if start not in forecast_times:
                forecast_times[start] = list(window.pred_lengths)
            else:
                forecast_times[start] += window.pred_lengths
            forecast_times[start] = sorted(forecast_times[start])

    # Get dataset
    for key in _LOADER_KEYS:
        kwargs.pop(key, None)
    model_discretization = kwargs.pop("model_discretization", None)
    dataset = get_dataset(
        is_train=False,
        model_type=model_type,
        pred_length=1,
        data_root=data_root,
        data_range=(0, 1),
        dtype=dtype,
        **kwargs,
    )
    metadata = get_dataset_metadata(dataset, model_discretization)

    # TODO consider adding sample idx when there's more than one simulation
    # Gather input data at start time and target data at prediction lengths.
    # Horizons past the eval HDF5 are open-loop: the solver still rolls out,
    # but targets (and supervised plots/diagnostics) are omitted for those steps.
    n_samples = len(dataset)
    forecasts: list[ForecastEvalEntry] = []
    for start, pred_lengths in forecast_times.items():
        if start < 0 or start >= n_samples:
            raise IndexError(
                f"Forecast start index {start} is outside the eval dataset "
                f"(length {n_samples})."
            )
        # Model input
        ic: SupervisedSample = dataset[start]
        input_dists = unsqueeze_batch_dim(ic.input.dists)
        input_mesoscopic = unsqueeze_batch_dim(ic.input.mesoscopic)
        input_observables = unsqueeze_batch_dim(ic.input.observables)
        # Forecast IC origin: ``start_idx`` is the wall-clock step for open-loop
        # rollout. Canonicalize even when the dataset omitted time metadata
        # (tests / incomplete input allowlists).
        input_observables["time_index"] = torch.tensor([start], dtype=torch.long)
        # Targets at eval times (dataset[start+H-1] yields target at start+H).
        all_target_dists, all_target_mesoscopic, all_target_observables = {}, {}, {}
        open_loop_horizons: list[int] = []
        for idx in pred_lengths:
            target_sample_idx = start + idx - 1
            if target_sample_idx >= n_samples:
                open_loop_horizons.append(idx)
                continue
            target_sample = dataset[target_sample_idx]
            all_target_dists[idx] = unsqueeze_batch_dim(target_sample.target.dists)
            all_target_mesoscopic[idx] = unsqueeze_batch_dim(
                target_sample.target.mesoscopic
            )
            all_target_observables[idx] = unsqueeze_batch_dim(
                target_sample.target.observables
            )
        if open_loop_horizons:
            warnings.warn(
                f"Forecast start={start}: horizons {open_loop_horizons} exceed "
                f"the eval dataset (length {n_samples}); rolling open-loop without "
                f"targets for those steps.",
                stacklevel=2,
            )
        forecasts.append(
            ForecastEvalEntry(
                batch=ForecastEvalBatch(
                    input=PhysicsBuckets(
                        dists=input_dists,
                        mesoscopic=input_mesoscopic,
                        observables=input_observables,
                    ),
                    targets=HorizonTargets(
                        dists=all_target_dists,
                        mesoscopic=all_target_mesoscopic,
                        observables=all_target_observables,
                    ),
                    units=dataset.units["system"] or "none",
                ),
                start_idx=start,
                pred_lengths=pred_lengths,
            )
        )
    return ForecastData(
        metadata=metadata,
        forecasts=forecasts,
        reconstructor=EquilibriumReconstructor.for_dataset(dataset, logger),
    )


# **kwargs is the open Hydra dataset block, forwarded to the dataset constructors.
def get_synthetic_equilibrium_data(
    *,
    case_id: str,
    model_type: str,
    batch_size: int,
    is_train: bool,
    process_config: ProcessConfig,
    pred_length: int = 1,
    num_workers: int = 2,
    num_prefetch: int = 2,
    dtype: torch.dtype = torch.float64,
    logger: NeurdeProcessLog,
    **kwargs: Any,  # noqa: ANN401
) -> TrainingData:
    """
    Build the train stream and the validation panel of the synthetic equilibrium data.

    The train stream is endless, and ``loop.max_steps`` ends the run. The validation
    panel holds ``valid_num_samples`` samples. The dataset draws the samples on
    ``generation_device``, or on the device of the process when it is not set. A CUDA
    device that is not available becomes the CPU.

    Args:
        case_id: Identifier of the case, used in messages and logs.
        model_type: Kind of model that the dataset feeds, for example ``learned_closure``.
        batch_size: Samples in a batch over all ranks.
        is_train: Whether the data trains a model. It must be True.
        process_config: Rank, world size and device of this process.
        pred_length: Horizon of the targets, in recorded frames after the input frame.
        num_workers: Loader worker processes.
        num_prefetch: Batches that each worker prefetches.
        dtype: Floating-point type of the samples.
        logger: Logger of the run.
        **kwargs: The open Hydra dataset block, which the function forwards to the
            dataset constructors. It requires ``valid_num_samples`` and reads
            ``data_type``, ``generation_device`` and ``model_discretization`` itself. It
            drops ``dataset_size``. The dataset constructors refuse any other key that
            they do not read.

    Returns:
        The ``train`` and ``valid`` splits, and the metadata of the train stream.

    Raises:
        ValueError: If ``is_train`` is False, the block has no ``valid_num_samples``, or
            the block has a key that the synthetic dataset does not read.
    """
    if not is_train:
        raise ValueError("synthetic_equilibrium data is only supported for training.")

    if "valid_num_samples" not in kwargs:
        raise ValueError(
            "synthetic_equilibrium requires valid_num_samples for the validation panel."
        )
    valid_num_samples = kwargs.pop("valid_num_samples")
    # Train is infinite (loop.max_steps); panel length is valid_num_samples only.
    # Drop leftover size so it cannot collide with the explicit valid constructor arg.
    kwargs.pop("dataset_size", None)
    kwargs.pop("data_type", None)
    model_discretization = kwargs.pop("model_discretization", None)

    dist_batch_size = rank_batch_size(batch_size, process_config)

    generation_device = kwargs.pop("generation_device", None)
    resolved_device = (
        generation_device if generation_device is not None else process_config.device
    )
    if resolved_device is not None:
        resolved = torch.device(resolved_device)
        if resolved.type == "cuda" and not torch.cuda.is_available():
            resolved_device = "cpu"
    kwargs.setdefault("device", resolved_device)

    train_dataset = SyntheticEquilibriumStreamDataset(
        process_config=process_config,
        logger=logger,
        pred_length=pred_length,
        dtype=dtype,
        batch_size=dist_batch_size,
        model_type=model_type,
        **kwargs,
    )
    valid_dataset = SyntheticEquilibriumDataset.validation_panel(
        valid_num_samples=valid_num_samples,
        batch_size=dist_batch_size,
        model_type=model_type,
        pred_length=pred_length,
        dtype=dtype,
        logger=logger,
        **kwargs,
    )
    metadata = get_dataset_metadata(train_dataset, model_discretization)
    train_loader, valid_loader = (
        load_split(
            dataset,
            name=name,
            case_id=case_id,
            data_range=data_range,
            batch_size=dist_batch_size,
            shuffle=False,
            num_workers=num_workers,
            num_prefetch=num_prefetch,
            process_config=process_config,
            logger=logger,
        )
        for dataset, name, data_range in (
            (train_dataset, "train", None),
            (valid_dataset, "valid", (0.0, 1.0)),
        )
    )
    return TrainingData(
        metadata=metadata,
        splits={
            "train": (train_dataset, train_loader),
            "valid": (valid_dataset, valid_loader),
        },
    )


# **kwargs is the open Hydra dataset block, forwarded to the dataset constructors.
def get_data(
    case_id: str,
    model_type: str,
    data_root: PathLike,
    is_train: bool,
    process_config: ProcessConfig,
    subsets: str | Sequence[str] | None = None,
    data_split: DataSplitFractions = None,
    dtype: torch.dtype = torch.float64,
    *,
    resident_bytes: int = 0,
    logger: NeurdeProcessLog,
    **kwargs: Any,  # noqa: ANN401
) -> TrainingData:
    """
    Load the train, valid and test splits, or the one ``all`` split, of a dataset.

    The synthetic equilibrium data goes to :func:`get_synthetic_equilibrium_data`. Every
    other dataset goes to :func:`get_training_data`. The loader holds a rollout split on
    the device when the split takes no more than ``resident_bytes``
    (:func:`~neurde.data.dataloader.resident_split`).

    Args:
        case_id: Identifier of the case, used in messages and logs.
        model_type: Kind of model that the dataset feeds, for example ``solver``.
        data_root: Directory that holds the simulations (``paths.data_root``).
        is_train: Whether the data trains a model.
        process_config: Rank, world size and device of this process.
        subsets: The split names that the call accepts. None accepts all.
        data_split: The fractions of the train, valid and test splits. None loads one
            split.
        dtype: Floating-point type of the samples.
        resident_bytes: Most bytes that a split can take when held on the device. The
            default 0 holds none.
        logger: Logger of the run.
        **kwargs: The open Hydra dataset block, which the function forwards to the
            dataset constructors. ``batch_size`` (default 32) and ``data_type`` are read
            here.

    Returns:
        The splits, by name, and the metadata of the data.
    """
    batch_size = kwargs.pop("batch_size", 32)
    if kwargs.get("data_type") == SYNTHETIC_DATA_TYPE:
        return get_synthetic_equilibrium_data(
            case_id=case_id,
            model_type=model_type,
            batch_size=batch_size,
            is_train=is_train,
            process_config=process_config,
            dtype=dtype,
            logger=logger,
            **kwargs,
        )
    return get_training_data(
        case_id=case_id,
        model_type=model_type,
        data_root=data_root,
        batch_size=batch_size,
        subsets=subsets,
        data_split=data_split,
        is_train=is_train,
        process_config=process_config,
        dtype=dtype,
        resident_bytes=resident_bytes,
        logger=logger,
        **kwargs,
    )
