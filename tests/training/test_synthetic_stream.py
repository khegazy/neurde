# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The step-budgeted synthetic stream schedule: `neurde/training/synthetic_stream.py`."""

from __future__ import annotations

import torch
from neurde.data.dataloader import get_dataloader
from neurde.runtime.distributed.process import single_process_config
from neurde.training.synthetic_stream import SyntheticStreamSchedule
from tests.support.cases import compose_synthetic
from tests.support.datasets import synthetic_stream

ACOUSTIC = compose_synthetic("testing/minimal", "acoustic_macroscopic")


def test_syncing_the_stream_offset_restores_the_cursor_of_the_loaders_dataset() -> None:
    """After a resume the stream restarts where the checkpoint left it: at the offset the
    checkpoint stored, else at ``global_step * batch_size`` samples in."""
    stream = synthetic_stream(ACOUSTIC, batch_size=4)
    loader = get_dataloader(
        stream, 4, False, 0, single_process_config(device=torch.device("cpu"))
    )
    schedule = SyntheticStreamSchedule(enabled=True, max_steps=1000)

    schedule.sync_dataset_offset(loader, global_step=0, offset=100)
    assert stream.start_sample_offset == 100

    schedule.sync_dataset_offset(loader, global_step=10)
    assert stream.start_sample_offset == 40


def test_a_disabled_schedule_leaves_the_stream_where_it_was() -> None:
    stream = synthetic_stream(ACOUSTIC, batch_size=4)
    loader = get_dataloader(
        stream, 4, False, 0, single_process_config(device=torch.device("cpu"))
    )

    SyntheticStreamSchedule(enabled=False, max_steps=None).sync_dataset_offset(
        loader, global_step=10, offset=100
    )

    assert stream.start_sample_offset == 0
