# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The on-the-fly train stream: `neurde/data/synthetic/streaming.py`."""

from __future__ import annotations

import io
import pickle
from multiprocessing.reduction import ForkingPickler

import pytest
import torch
from hypothesis import given, settings
from neurde.config.components.metric_terms import parse_loss_map
from neurde.data.loading import get_data
from neurde.data.sample import collate_supervised_samples
from neurde.data.synthetic.streaming import SyntheticEquilibriumStreamDataset
from neurde.evaluation import Metrics
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.process import make_process_config
from tests.support import strategies as st_k
from tests.support.assertions import narrow
from tests.support.cases import compose_synthetic
from tests.support.datasets import synthetic_kwargs, synthetic_stream
from tests.support.training import flat_sample
from torch.utils.data import DataLoader

ACOUSTIC = compose_synthetic("testing/minimal", "acoustic_macroscopic")


def _densities(
    offset: int, count: int, *, num_workers: int = 0
) -> list[tuple[float, ...]]:
    """The first *count* samples' densities of a stream resumed at *offset*."""
    stream = synthetic_stream(ACOUSTIC)
    stream.set_start_sample_offset(offset)
    loader = DataLoader(
        stream,
        batch_size=1,
        num_workers=num_workers,
        collate_fn=collate_supervised_samples,
        multiprocessing_context="fork" if num_workers else None,
    )
    seen: list[tuple[float, ...]] = []
    for batch in loader:
        seen.append(tuple(batch.input.observables["density"].reshape(-1).tolist()))
        if len(seen) >= count:
            break
    return seen


@pytest.mark.property
@settings(max_examples=10)
@given(layout=st_k.worker_streams())
def test_loader_workers_tile_the_sample_sequence_from_the_resume_offset(
    layout: st_k.WorkerStream,
) -> None:
    """Each worker owns every ``num_workers``-th sample at or after the offset, so the
    workers together read each of the next samples exactly once, none skipped."""
    total = layout.num_workers * layout.per_worker

    read = _densities(layout.offset, total, num_workers=layout.num_workers)

    sequence = _densities(0, layout.offset + total)[layout.offset :]
    assert sorted(read) == sorted(sequence)


@pytest.mark.parametrize("offset", [10, 100])
def test_a_resumed_stream_continues_the_sequence_it_was_interrupted_in(
    offset: int,
) -> None:
    baseline = _densities(0, offset + 5)

    assert _densities(offset, 5) == baseline[offset:]


def test_the_stream_reports_what_the_trainer_asks_of_a_dataset() -> None:
    stream = synthetic_stream(ACOUSTIC)
    sample = next(iter(stream))

    assert stream.N_spatial_dims == len(stream.spatial_shape) == 2
    assert stream.target_dists == ["Feq"]
    assert stream.is_temporal is False
    assert sample.target.dists["Feq"].shape == (9, 1, 1)


def test_the_stream_gives_the_trainers_metrics_what_it_scores() -> None:
    """`Metrics` is built from the stream's own rank and temporality, and scores the
    equilibrium of a stream batch against itself at zero."""
    stream = synthetic_stream(ACOUSTIC)
    loss = parse_loss_map({"mse": {"scale": 1.0, "observables": ["Feq"]}})
    assert loss is not None
    metrics = Metrics(
        loss, stream.N_spatial_dims, stream.is_temporal, torch.device("cpu")
    )
    batch = next(
        iter(DataLoader(stream, batch_size=4, collate_fn=collate_supervised_samples))
    )
    equilibrium = batch.target.dists["Feq"]

    total, results = metrics(flat_sample({"Feq": equilibrium}, {"Feq": equilibrium}))

    assert set(results) == {"mse-Feq"}
    assert results["mse-Feq"].item() == 0.0
    assert total.item() == 0.0


@pytest.mark.gpu
def test_gpu_generation_spawns_its_workers_once_cuda_is_initialized() -> None:
    """Forking after CUDA init breaks the child: loader workers must spawn."""
    torch.zeros(1, device="cuda")
    data = get_data(
        case_id="acoustic",
        model_type="learned_closure",
        data_root="",
        is_train=True,
        process_config=make_process_config(
            is_distributed=False, world_size=1, device=torch.device("cuda:0")
        ),
        num_workers=2,
        dtype=torch.float64,
        logger=NeurdeProcessLog.null("neurde.tests"),
        **synthetic_kwargs(ACOUSTIC, batch_size=4),
    )

    train_dataset, train_loader = data.splits["train"]
    assert (
        narrow(train_dataset, SyntheticEquilibriumStreamDataset).device.type == "cuda"
    )
    assert train_loader.multiprocessing_context.get_start_method() == "spawn"
    batch = next(iter(train_loader))
    assert batch.target.dists["Feq"].shape == (4, 9, 1, 1)


def test_a_stream_pickles_for_spawn_workers_and_draws_the_same_samples() -> None:
    """A spawned loader worker gets the stream through a pickle: it keeps its place in
    the sample sequence and its logger by name, and builds the generator again."""
    stream = synthetic_stream(ACOUSTIC)
    stream.set_start_sample_offset(3)
    buffer = io.BytesIO()
    ForkingPickler(buffer, pickle.HIGHEST_PROTOCOL).dump(stream)
    buffer.seek(0)

    restored = pickle.load(buffer)

    assert isinstance(restored.logger, NeurdeProcessLog)
    assert restored.logger.name == stream.logger.name
    assert restored.start_sample_offset == 3
    torch.testing.assert_close(
        next(iter(restored)).input.observables["density"],
        next(iter(stream)).input.observables["density"],
    )
