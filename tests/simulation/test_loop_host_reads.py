# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What the accepted-step loop reads from the device and the host between steps.

The loop runs once per step of a rollout the trainer takes tens of thousands of times,
and a device read (``time`` is a device tensor) is a host sync that keeps the host from
queueing the next step while the device works. So it reads only what it acts on.
"""

from __future__ import annotations

import psutil
import pytest
import torch
from neurde.simulation.stopping import finalize_stop_reason, should_continue_rollout
from tests.support.cases import compose_case
from tests.support.rollout_files import simulate

STEPS = 8


def test_a_rollout_of_a_fixed_length_does_not_read_the_clock() -> None:
    """An empty carrier has no clock to read: any read of it is a ``KeyError``."""
    assert should_continue_rollout(
        observables={},
        accepted_step=3,
        pred_length=4,
        max_accepted_steps=None,
        t_end=None,
    )
    assert (
        finalize_stop_reason(
            observables={},
            accepted_step=4,
            stop_reason="completed",
            pred_length=4,
            max_accepted_steps=None,
            t_end=None,
        )
        == "completed"
    )


@pytest.mark.parametrize(("time", "expected"), [(0.4, True), (0.5, False)])
def test_a_rollout_to_an_end_time_reads_the_clock(time: float, expected: bool) -> None:
    observables = {"time": torch.tensor(time, dtype=torch.float64)}

    assert (
        should_continue_rollout(
            observables=observables,
            accepted_step=3,
            pred_length=None,
            max_accepted_steps=None,
            t_end=0.5,
        )
        is expected
    )


def test_the_memory_peaks_are_sampled_at_the_heartbeat_not_at_every_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each sample reads the process and the system (and on a GPU the driver), which is
    work on the host between two steps: the peaks are taken at the start, at each
    heartbeat and at the end."""
    samples = []
    virtual_memory = psutil.virtual_memory

    def counted() -> object:
        samples.append(1)
        return virtual_memory()

    monkeypatch.setattr(psutil, "virtual_memory", counted)

    def sampled(every_n: int) -> int:
        samples.clear()
        run_cfg = compose_case(
            "testing/minimal",
            [
                f"case.discretization.temporal.grid={STEPS}",
                f"runtime_logging.every_n={every_n}",
            ],
        )
        simulate(run_cfg)
        return len(samples)

    assert sampled(every_n=2) - sampled(every_n=1000) == STEPS // 2
