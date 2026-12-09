# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A loader rebuilt around a changed dataset or batch size, and a split held on the device:

`neurde/data/dataloader.py`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from neurde.data.dataloader import get_dataloader, rank_batch_size, rebuilt_dataloader
from neurde.data.rollout.dataset import NeurdeDataset
from neurde.data.sample import SupervisedSample
from neurde.data.sampling import EpochSampler
from neurde.runtime.distributed.process import make_process_config
from tests.support.training import trainer_for

ROOM = 2**30
"""Bytes a test split may hold: far more than its few samples take."""


def _same_batch(a: SupervisedSample, b: SupervisedSample) -> None:
    assert a.units == b.units
    for side_a, side_b in ((a.input, b.input), (a.target, b.target)):
        for bag_a, bag_b in (
            (side_a.dists, side_b.dists),
            (side_a.mesoscopic, side_b.mesoscopic),
            (side_a.observables, side_b.observables),
            (side_a.obstacles, side_b.obstacles),
        ):
            assert bag_a.keys() == bag_b.keys()
            for key in bag_a:
                assert bag_a[key].dtype == bag_b[key].dtype, key
                assert torch.equal(bag_a[key], bag_b[key]), key


def test_a_rebuilt_loader_keeps_its_workers_and_prefetch_and_takes_a_new_batch_size(
    tmp_path: Path,
) -> None:
    trainer, _ = trainer_for("testing/minimal", tmp_path=tmp_path, batch_size=1)
    loader = get_dataloader(
        trainer.train_loader.dataset,
        batch_size=2,
        shuffle=True,
        num_workers=1,
        process_config=trainer.process_config,
        num_prefetch=3,
    )

    same = rebuilt_dataloader(
        loader, process_config=trainer.process_config, shuffle=True
    )
    resized = rebuilt_dataloader(
        loader, process_config=trainer.process_config, shuffle=False, batch_size=4
    )

    assert (same.batch_size, same.num_workers, same.prefetch_factor) == (2, 1, 3)
    assert (resized.batch_size, resized.num_workers, resized.prefetch_factor) == (
        4,
        1,
        3,
    )
    assert same.dataset is loader.dataset


def test_a_train_split_held_on_the_device_gives_the_batches_the_file_gives(
    tmp_path: Path,
) -> None:
    """Same samples, same order, same dtypes: only where they are read from differs."""
    trainer, _ = trainer_for(
        "testing/minimal", tmp_path=tmp_path, task="train_solver", pred_length=3
    )
    plain, resident = (
        get_dataloader(
            trainer.train_loader.dataset,
            batch_size=3,
            shuffle=True,
            num_workers=0,
            process_config=trainer.process_config,
            resident_bytes=resident_bytes,
        )
        for resident_bytes in (0, ROOM)
    )
    for loader in (plain, resident):
        assert isinstance(loader.sampler, EpochSampler)
        loader.sampler.set_epoch(0)

    assert plain.resident is None
    assert resident.resident is not None
    assert len(plain) == len(resident) > 0
    for read, held in zip(plain, resident, strict=True):
        _same_batch(read, held)


def test_an_evaluation_split_held_on_the_device_gives_every_sample_the_file_gives(
    tmp_path: Path,
) -> None:
    """The loader's own random sampler orders it, so the samples are compared by their
    step."""
    trainer, _ = trainer_for(
        "testing/minimal", tmp_path=tmp_path, task="train_solver", pred_length=3
    )
    dataset = trainer.eval_dataset("valid")
    assert isinstance(dataset, NeurdeDataset)
    by_step = []
    for resident_bytes in (0, ROOM):
        loader = get_dataloader(
            dataset,
            batch_size=3,
            shuffle=False,
            num_workers=0,
            process_config=trainer.process_config,
            resident_bytes=resident_bytes,
        )
        assert (loader.resident is not None) == bool(resident_bytes)
        rows = {}
        for batch in loader:
            for row, step in enumerate(
                batch.input.observables["time_index"].flatten(1)[:, 0]
            ):
                rows[int(step)] = batch.slice(row, row + 1)
        by_step.append(rows)

    read, held = by_step
    assert len(read) == len(dataset)
    assert read.keys() == held.keys()
    for step in read:
        _same_batch(read[step], held[step])


def test_a_batch_from_a_held_split_is_a_copy_the_consumer_may_write_to(
    tmp_path: Path,
) -> None:
    trainer, _ = trainer_for("testing/minimal", tmp_path=tmp_path)
    loader = get_dataloader(
        trainer.train_loader.dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        process_config=trainer.process_config,
        resident_bytes=ROOM,
    )
    assert loader.resident is not None
    first = next(iter(loader))
    first.input.observables["density"].fill_(-1.0)

    again = next(iter(loader))

    assert bool((again.input.observables["density"] != -1.0).all())


def test_a_split_over_the_budget_is_read_from_its_file(tmp_path: Path) -> None:
    trainer, _ = trainer_for("testing/minimal", tmp_path=tmp_path)
    dataset = trainer.train_loader.dataset

    def held(resident_bytes: int) -> bool:
        loader = get_dataloader(
            dataset,
            batch_size=1,
            shuffle=True,
            num_workers=0,
            process_config=trainer.process_config,
            resident_bytes=resident_bytes,
        )
        return loader.resident is not None

    assert not held(0)
    assert not held(1)
    assert held(ROOM)


def test_a_train_split_with_an_augmentation_is_not_held(tmp_path: Path) -> None:
    """Its samples are new on every read: holding one reading would freeze them."""
    trainer, _ = trainer_for("testing/minimal", tmp_path=tmp_path)
    dataset = trainer.train_loader.dataset
    assert isinstance(dataset, NeurdeDataset)
    dataset.transform = lambda sample: sample

    loader = get_dataloader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        process_config=trainer.process_config,
        resident_bytes=ROOM,
    )

    assert loader.resident is None


def test_a_rebuilt_loader_keeps_the_held_split_until_the_horizon_changes(
    tmp_path: Path,
) -> None:
    trainer, _ = trainer_for(
        "testing/minimal",
        tmp_path=tmp_path,
        task="train_solver",
        pred_length=3,
        steps=40,
    )
    dataset = trainer.train_loader.dataset
    assert isinstance(dataset, NeurdeDataset)
    loader = get_dataloader(
        dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0,
        process_config=trainer.process_config,
        resident_bytes=ROOM,
    )
    split = loader.resident
    assert split is not None

    resized = rebuilt_dataloader(
        loader, process_config=trainer.process_config, shuffle=True, batch_size=4
    )
    dataset.reset_pred_length(2)
    stale = next(iter(loader))
    longer = rebuilt_dataloader(
        loader, process_config=trainer.process_config, shuffle=True
    )

    assert resized.resident is split
    # The old loader reads the dataset it is over, at the horizon the dataset has now.
    assert stale.target.observables["time"].shape[-1] == 2
    assert longer.resident is not None
    assert longer.resident is not split
    assert longer.resident.holds(dataset)
    assert next(iter(longer)).target.observables["time"].shape[-1] == 2


def test_training_a_split_held_on_the_device_ends_where_training_from_the_file_does(
    tmp_path: Path,
) -> None:
    """The run's setting reaches the loaders, and the loop trains the same weights."""
    finished = {}
    for gib in ("0", "1"):
        trainer, model = trainer_for(
            "testing/minimal",
            f"launch.resident_data_gib={gib}",
            tmp_path=tmp_path / gib,
            batch_size=2,
        )
        assert (trainer.train_loader.resident is not None) == (gib == "1")
        trainer.train(model=model)
        finished[gib] = {
            name: tensor.detach().clone() for name, tensor in model.state_dict().items()
        }

    assert finished["0"].keys() == finished["1"].keys()
    for name, tensor in finished["0"].items():
        assert torch.equal(tensor, finished["1"][name]), name


def test_a_batch_that_the_ranks_cannot_split_evenly_is_refused() -> None:
    process_config = make_process_config(
        device=torch.device("cpu"), is_distributed=True, world_size=4
    )

    assert rank_batch_size(8, process_config) == 2
    with pytest.raises(ValueError, match=r"batch_size=6 .* multiple of the world size"):
        rank_batch_size(6, process_config)
