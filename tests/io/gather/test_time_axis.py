# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for :class:`~neurde.io.gather.time_axis.TimeAxisSession`."""

from __future__ import annotations

import math

import pytest
from hypothesis import given
from neurde.config.components.io import IOConfig
from neurde.io.gather.time_axis import (
    DEFAULT_MAX_STEPS,
    AdaptiveSlots,
    FixedSlots,
    TimeAxisSession,
    expanded_record_length,
    record_length_headroom,
    run_max_steps,
)
from tests.support import strategies as st_k
from tests.support.contexts import adaptive_time


def test_fixed_session_never_expands() -> None:
    session = TimeAxisSession.fixed(100)
    assert isinstance(session.policy, FixedSlots)
    assert session.expandable is False
    expanded: list[int] = []
    session.ensure_capacity(99, 0.0, current_length=100, expand=expanded.append)
    assert expanded == []


def test_for_time_expands_when_projection_exceeds_capacity() -> None:
    session = TimeAxisSession.for_time(
        adaptive_time(t_end=0.16, max_steps=200_000),
        IOConfig(expandable_time_axis=True, adaptive_time_slots=True),
        reserved=6287,
        max_steps=200_000,
    )
    assert isinstance(session.policy, AdaptiveSlots)
    assert session.expandable is True
    session.note_dt(2.544529e-5)
    # Grow only triggers inside the imminent-slots window.
    expanded: list[int] = []
    session.ensure_capacity(6260, 0.159, current_length=6287, expand=expanded.append)
    assert len(expanded) == 1
    assert expanded[0] > 6287
    assert session.reserved == expanded[0]


def test_for_time_skips_expand_when_slots_remain() -> None:
    session = TimeAxisSession.for_time(
        adaptive_time(t_end=1.0, max_steps=10_000),
        IOConfig(expandable_time_axis=True),
        reserved=5000,
        max_steps=10_000,
    )
    session.note_dt(1e-3)
    expanded: list[int] = []
    session.ensure_capacity(100, 0.1, current_length=5000, expand=expanded.append)
    assert expanded == []


def test_for_time_finalize_trim_updates_reserved() -> None:
    session = TimeAxisSession.for_time(
        adaptive_time(t_end=1.0, max_steps=1000),
        IOConfig(trim_unused_time_slots=True, expandable_time_axis=True),
        reserved=500,
        max_steps=1000,
    )
    for step in range(1, 51):
        session.note_saved(step)
    trimmed_to: list[int] = []

    def _trim(n: int) -> int:
        trimmed_to.append(n)
        return 2

    used = session.finalize_trim(trim=_trim)
    assert used == 50
    assert trimmed_to == [50]
    assert session.reserved == 50


def test_ensure_capacity_grows_incrementally_from_single_slot() -> None:
    session = TimeAxisSession.for_time(
        adaptive_time(t_end=0.2, max_steps=1000),
        IOConfig(expandable_time_axis=True),
        reserved=866,
        max_steps=1000,
    )
    session.note_dt(9.0e-4)
    expanded: list[int] = []
    session.ensure_capacity(1, 0.0, current_length=1, expand=expanded.append)
    assert len(expanded) == 1
    assert expanded[0] < 866


def test_ensure_capacity_raises_when_cap_exhausted() -> None:
    session = TimeAxisSession.for_time(
        adaptive_time(t_end=1.0, max_steps=100),
        IOConfig(expandable_time_axis=True),
        reserved=100,
        max_steps=100,
    )
    session.min_dt = 1e-12
    with pytest.raises(RuntimeError, match="capacity exhausted"):
        session.ensure_capacity(101, 0.5, current_length=100, expand=lambda _n: None)


def test_an_adaptive_rollout_is_capped_at_the_steps_its_grid_states() -> None:
    assert run_max_steps(adaptive_time(t_end=0.1, max_steps=99)) == 99
    assert run_max_steps(adaptive_time(t_end=0.1)) == DEFAULT_MAX_STEPS


@pytest.mark.property
@given(request=st_k.record_length_requests())
def test_an_expanded_reservation_jumps_to_the_need_within_the_cap(
    request: tuple[int, int, int],
) -> None:
    """One growth step reaches the projected need plus headroom, never exceeds the
    larger of the cap and what is already reserved, and always grows while the cap
    allows it."""
    needed, current, cap = request

    target = expanded_record_length(needed, current, cap=cap)

    wanted = max(needed + record_length_headroom(needed), current + 1)
    assert target >= min(cap, wanted)
    assert target <= max(cap, current)
    if cap > current:
        assert target > current


@pytest.mark.property
@given(request=st_k.record_length_requests())
def test_the_headroom_is_at_least_a_floor_and_a_twentieth_and_never_shrinks(
    request: tuple[int, int, int],
) -> None:
    smaller, larger = sorted(request[:2])

    assert record_length_headroom(smaller) >= 64
    assert record_length_headroom(smaller) >= math.ceil(0.05 * smaller)
    assert record_length_headroom(larger) >= record_length_headroom(smaller)
