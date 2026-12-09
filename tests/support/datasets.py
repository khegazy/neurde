# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Datasets over a rollout a test writes: the real `NeurdeDataset`, a few samples long.

For tests of what consumes a dataset (samplers, loaders) and does not care which values
it holds. The file is the one a real simulation writes (`written_rollout`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import torch
from neurde.config.run_models import NeurdeRunConfig
from neurde.data.dataset_kwargs import enrich_dataset_kwargs
from neurde.data.rollout.dataset import NeurdeDataset
from neurde.data.sample import SupervisedSample
from neurde.data.synthetic import (
    SyntheticEquilibriumDataset,
    SyntheticEquilibriumStreamDataset,
)
from neurde.io.dataset.layout import tier_rollout_path
from neurde.io.dataset.paths import simulation_dir
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.process import single_process_config
from tests.support.cases import train_task
from tests.support.rollout_files import written_rollout


def tiny_dataset(
    case: str,
    *overrides: str,
    steps: int,
    tmp_path: Path,
    is_train: bool = True,
    pred_length: int = 1,
    n_targets: int | None = None,
    temporal_sampling: Literal["linear", "logarithmic"] = "logarithmic",
    min_time_index: int | None = None,
    is_temporal: bool = True,
    model_type: Literal[
        "solver", "learned_closure", "stabilizer", "surrogate"
    ] = "solver",
    backend: Literal["hdf5", "adios2"] = "hdf5",
) -> NeurdeDataset:
    """
    A temporal solver `NeurdeDataset` over a *steps*-step rollout of *case*.

    The production driver writes the rollout under *tmp_path* (`written_rollout`; pass
    a small ``case.discretization.spatial.grid`` in *overrides* to keep it light), and
    the dataset reads density and velocity from it one step ahead, whole file, float64.
    Its length is the number of ``(rollout, step)`` pairs the file holds, so a longer
    *steps* is a longer dataset.

    The sampling knobs are the dataset's own: *pred_length* the horizon, *n_targets* how
    many of its steps are supervised (fewer than *pred_length* spaces them by
    *temporal_sampling*), *min_time_index* the earliest input frame, *is_temporal* a
    rollout (True) or single-frame samples (False), *model_type* whom the sample is for,
    *backend* the rollout file format (``hdf5`` or ``adios2``).
    """
    path = written_rollout(
        case, *overrides, tmp_path=tmp_path, steps=steps, backend=backend
    )
    return rollout_dataset(
        path,
        is_train=is_train,
        model_type=model_type,
        pred_length=pred_length,
        n_targets=n_targets,
        temporal_sampling=temporal_sampling,
        min_time_index=min_time_index,
        is_temporal=is_temporal,
    )


Names = Sequence[str] | str | None
"""Variables a dataset reads: a list of names, ``"all"``, or ``None`` for none."""


def rollout_dataset(
    path: Path,
    *,
    is_train: bool = True,
    model_type: Literal[
        "solver", "learned_closure", "stabilizer", "surrogate"
    ] = "solver",
    is_temporal: bool = True,
    pred_length: int = 1,
    n_targets: int | None = None,
    temporal_sampling: Literal["linear", "logarithmic"] = "logarithmic",
    min_time_index: int | None = None,
    step_spacing: int | None = None,
    input_history: int = 1,
    input_history_stride: int = 1,
    data_range: tuple[float, float] = (0.0, 1.0),
    input_dists: Names = ("F",),
    input_observables: Names = ("density", "velocity"),
    input_mesoscopic: Names = None,
    input_obstacles: Names = None,
    target_dists: Names = ("F",),
    target_observables: Names = ("density", "velocity"),
    target_mesoscopic: Names = None,
    target_obstacles: Names = None,
    reconstruction_configs: Mapping[str, Mapping[str, str]] | None = None,
    reconstruction_observables: Sequence[str] = (),
    lattice_config: Mapping[str, Any] | None = None,
    transform: Callable[[SupervisedSample], SupervisedSample] | None = None,
    conditions: Sequence[str] = (),
    physics_config: Mapping[str, Any] | None = None,
) -> NeurdeDataset:
    """
    The real `NeurdeDataset` over the rollout file *path*, float64, whole file by
    default.

    For a test that picks which variables are read: each of *input_dists*,
    *input_observables*, *input_obstacles* (and the ``target_`` ones) is a list of names,
    ``"all"`` or ``None`` for none. *data_range* is the fraction of the time axis the
    split covers. *reconstruction_configs* (label to its ``{"type": ...}`` block) and
    *reconstruction_observables* say how a missing equilibrium is rebuilt instead of
    read, on *lattice_config*'s lattice. *transform* is the augmentation the train split
    applies to its samples. *conditions* are the labels a model reads that the rollout has
    no field for, taken from the recorded scalars or from *physics_config*'s parameters.
    *input_history* frames, *input_history_stride* recorded frames apart, are read of
    every input population and observable.
    The other knobs are `tiny_dataset`'s.
    """

    def names(value: Names) -> list[str] | str | None:
        return (
            list(value)
            if isinstance(value, Sequence) and not isinstance(value, str)
            else value
        )

    def listed(value: Names) -> list[str] | None:
        return (
            None
            if value is None
            else [value]
            if isinstance(value, str)
            else list(value)
        )

    return NeurdeDataset(
        simulation="",
        file_name=path.name,
        data_root=str(path.parent),
        is_train=is_train,
        model_type=model_type,
        pred_length=pred_length,
        n_targets=n_targets,
        temporal_sampling=temporal_sampling,
        min_time_index=min_time_index,
        step_spacing=step_spacing,
        input_history=input_history,
        input_history_stride=input_history_stride,
        is_temporal=is_temporal,
        input_dists=listed(input_dists),
        input_observables=names(input_observables),
        input_mesoscopic=listed(input_mesoscopic),
        input_obstacles=listed(input_obstacles),
        target_dists=listed(target_dists),
        target_observables=names(target_observables),
        target_mesoscopic=listed(target_mesoscopic),
        target_obstacles=listed(target_obstacles),
        data_range=data_range,
        dtype=torch.float64,
        equilibrium_reconstruction_configs=(
            None
            if reconstruction_configs is None
            else {k: dict(v) for k, v in reconstruction_configs.items()}
        ),
        equilibrium_reconstruction_observables=list(reconstruction_observables),
        lattice_config=lattice_config,
        transform=transform,
        conditions=conditions,
        physics_config=physics_config,
    )


def synthetic_kwargs(
    run_cfg: NeurdeRunConfig,
    *,
    batch_size: int = 4,
    random_seed: int = 123,
    valid_num_samples: int = 12,
) -> dict[str, Any]:
    """
    The dataset keywords a composed pretraining *run_cfg* hands to `get_data`, made small.

    The lattice, physics, closure, sampling and observables are the run's own
    (`tests.support.cases.compose_synthetic`); what is fixed here is the size: samples
    on a ``1 x 1`` grid (what the closure sees is a state, not a field), *batch_size*
    drawn at a time from *random_seed*, a validation panel of *valid_num_samples*.
    """
    kwargs = enrich_dataset_kwargs(run_cfg, train_task(run_cfg).train.dataset)
    kwargs.update(
        spatial_shape=[1, 1],
        batch_size=batch_size,
        random_seed=random_seed,
        valid_num_samples=valid_num_samples,
    )
    return kwargs


def synthetic_constructor_kwargs(
    run_cfg: NeurdeRunConfig, *, batch_size: int = 4, random_seed: int = 123
) -> dict[str, Any]:
    """
    The keywords of `synthetic_kwargs` that the synthetic dataset constructors read.

    `get_data` reads ``valid_num_samples``, ``data_type`` and ``generation_device``
    itself, and a constructor refuses them.
    """
    kwargs = synthetic_kwargs(run_cfg, batch_size=batch_size, random_seed=random_seed)
    for key in ("valid_num_samples", "data_type", "generation_device"):
        del kwargs[key]
    return kwargs


def synthetic_dataset(
    run_cfg: NeurdeRunConfig,
    *,
    mode: Literal["macroscopic", "mesoscopic"] = "macroscopic",
    is_train: bool = True,
    subset: Literal["train", "valid", "test"] = "train",
    dataset_size: int = 16,
    batch_size: int = 4,
    random_seed: int = 123,
    logger: NeurdeProcessLog | None = None,
) -> SyntheticEquilibriumDataset:
    """
    The real synthetic-equilibrium dataset of a composed pretraining *run_cfg*, one cell
    wide (`synthetic_kwargs`), *dataset_size* samples of it.

    *mode* draws macroscopic states and builds the equilibrium targets from them, or
    draws distributions and recovers the observables (a mesoscopic run needs a
    ``mesoscopic`` sampling block). The dataset's *logger* is quiet unless given one.
    """
    kwargs = synthetic_constructor_kwargs(
        run_cfg, batch_size=batch_size, random_seed=random_seed
    )
    kwargs.update(generation_mode=mode, dataset_size=dataset_size)
    if mode == "mesoscopic":
        kwargs["input_dists"] = ["F"]
    return SyntheticEquilibriumDataset(
        is_train=is_train,
        model_type="learned_closure",
        subset=subset,
        data_range=(0.0, 1.0),
        dtype=torch.float64,
        logger=logger or NeurdeProcessLog.null("neurde.tests.synthetic_dataset"),
        **kwargs,
    )


def synthetic_stream(
    run_cfg: NeurdeRunConfig, *, batch_size: int = 4, random_seed: int = 2025
) -> SyntheticEquilibriumStreamDataset:
    """The real on-the-fly synthetic train stream of a composed pretraining *run_cfg*."""
    kwargs = synthetic_constructor_kwargs(
        run_cfg, batch_size=batch_size, random_seed=random_seed
    )
    return SyntheticEquilibriumStreamDataset(
        process_config=single_process_config(device=torch.device("cpu")),
        logger=NeurdeProcessLog.null("neurde.tests.synthetic_stream"),
        model_type="learned_closure",
        dtype=torch.float64,
        **kwargs,
    )


def tier_output_path(run_cfg: NeurdeRunConfig, targets_spatial: list[int]) -> Path:
    """Where the coarse-grained rollout of a tier of *run_cfg* is written, before it
    runs."""
    return tier_rollout_path(
        simulation_dir(run_cfg), targets_spatial, backend=str(run_cfg.io.backend)
    )
