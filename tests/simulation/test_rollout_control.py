# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""A rollout's recording device: ``RolloutControl.recording_device``."""

from __future__ import annotations

import torch
from neurde.simulation.rollout_control import RolloutControl

CUDA = torch.device("cuda:0")


def test_a_forecast_kept_in_memory_stays_on_the_compute_device() -> None:
    """Training reads its loss from the forecast and compares it with targets on the
    compute device; a rollout not written to disk therefore does not move it."""
    assert RolloutControl(save_results=False).recording_device(CUDA) == CUDA


def test_a_forecast_written_to_disk_is_gathered_on_the_cpu() -> None:
    assert RolloutControl(save_results=True).recording_device(CUDA).type == "cpu"


def test_an_output_device_that_was_asked_for_wins_over_the_default() -> None:
    asked = RolloutControl(save_results=True, output_device="cuda:1")
    assert asked.recording_device(CUDA) == torch.device("cuda:1")
    kept = RolloutControl(save_results=False, output_device=torch.device("cpu"))
    assert kept.recording_device(CUDA).type == "cpu"
