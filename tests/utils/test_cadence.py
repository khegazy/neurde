# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Step gates for logging and recording (`neurde/utils/cadence.py`)."""

from __future__ import annotations

import pytest
from hypothesis import given
from neurde.utils.cadence import should_log_every_n_step, should_record_every_n_step
from tests.support import strategies as st_k


@pytest.mark.property
@given(every_n=st_k.save_cadences(), steps=st_k.step_counts(maximum=40))
def test_the_recorded_steps_are_the_first_the_multiples_of_the_cadence_and_the_final(
    every_n: int, steps: int
) -> None:
    recorded = {
        step
        for step in range(1, steps + 1)
        if should_record_every_n_step(step, every_n, force_final=step == steps)
    }
    expected = {1, steps, *range(every_n, steps + 1, every_n)}
    assert recorded == (expected if every_n > 1 else set(range(1, steps + 1)))
    assert not should_record_every_n_step(2, 3)


def test_a_burst_records_consecutive_steps_ending_on_each_multiple_of_the_cadence() -> (
    None
):
    recorded = [
        step
        for step in range(1, 21)
        if should_record_every_n_step(step, 5, burst=2, force_final=step == 20)
    ]

    assert recorded == [1, 4, 5, 9, 10, 14, 15, 19, 20]


@pytest.mark.property
@given(cadence=st_k.save_bursts(), steps=st_k.step_counts(maximum=40))
def test_a_burst_of_one_is_a_single_step_and_a_longer_one_adds_the_steps_before(
    cadence: tuple[int, int], steps: int
) -> None:
    every_n, burst = cadence
    recorded = {
        step
        for step in range(1, steps + 1)
        if should_record_every_n_step(
            step, every_n, burst=burst, force_final=step == steps
        )
    }
    expected = {1, steps} | {
        step
        for multiple in range(every_n, steps + every_n, every_n)
        for step in range(multiple - burst + 1, multiple + 1)
        if 1 <= step <= steps
    }
    assert recorded == expected


def test_should_log_every_n_step() -> None:
    assert should_log_every_n_step(7, 1)
    assert should_log_every_n_step(7, 500) is False
    assert should_log_every_n_step(500, 500)
    assert should_log_every_n_step(500, 500, force_final=True)
    assert not should_log_every_n_step(500, 0)
    assert should_log_every_n_step(0, 500)
    assert not should_log_every_n_step(0, 500, skip_nonpositive=True)
    assert should_log_every_n_step(500, 500, skip_nonpositive=True)
