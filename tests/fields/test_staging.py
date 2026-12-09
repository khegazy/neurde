# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/fields/staging.py`: snapshots staged in reusable host buffers.

A staged snapshot holds the values the leaves had when it was taken, in memory the
simulation cannot overwrite; its buffers are the same memory again once the writer has
released them; and a pool with every slot staged hands out none rather than waiting.
The device path (pinned buffers, an asynchronous copy ordered on the producing stream)
needs a CUDA device and is the `gpu` test at the end.
"""

from __future__ import annotations

import pytest
import torch
from neurde.fields.recording import RecordingLeaf, RecordingPayload
from neurde.fields.staging import StagingPool, StagingSlot


def _payload(scale: float = 1.0) -> RecordingPayload:
    return RecordingPayload(
        observables={
            "density": scale * torch.arange(6.0).reshape(1, 1, 2, 3),
            "time": 0.5 * scale,
        },
        mesoscopic={"dists": {"F": scale * torch.arange(18.0).reshape(1, 2, 3, 3)}},
        boundary={"velocity": scale * torch.ones(2)},
    )


def _tensor(leaf: RecordingLeaf | dict[str, RecordingLeaf]) -> torch.Tensor:
    assert isinstance(leaf, torch.Tensor)
    return leaf


def _tensors(payload: RecordingPayload) -> list[torch.Tensor]:
    dists = payload.mesoscopic["dists"]
    assert isinstance(dists, dict)
    return [
        _tensor(payload.observables["density"]),
        _tensor(dists["F"]),
        _tensor(payload.boundary["velocity"]),
    ]


def _acquire(pool: StagingPool) -> StagingSlot:
    slot = pool.acquire()
    assert slot is not None
    return slot


def test_a_staged_snapshot_keeps_the_values_it_was_taken_with() -> None:
    pool = StagingPool(2)
    source = _payload()
    slot = _acquire(pool)

    staged = source.staged(slot)
    staged.wait_staged()
    _tensor(source.observables["density"]).mul_(100.0)

    expected = _payload()
    for got, want in zip(_tensors(staged), _tensors(expected), strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert staged.observables["time"] == expected.observables["time"]
    assert staged.staging is slot


def test_a_released_slot_stages_the_next_snapshot_in_the_same_memory() -> None:
    pool = StagingPool(1)
    slot = _acquire(pool)
    first = _payload().staged(slot)
    addresses = [t.data_ptr() for t in _tensors(first)]
    first.release_staged()

    again = _acquire(pool)
    assert again is slot
    second = _payload(2.0).staged(again)

    assert [t.data_ptr() for t in _tensors(second)] == addresses
    for got, want in zip(_tensors(second), _tensors(_payload(2.0)), strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)

    second.release_staged()
    assert _acquire(pool) is slot


def test_a_pool_with_every_slot_staged_hands_out_none_until_one_is_released() -> None:
    pool = StagingPool(2)
    first = _acquire(pool)
    _acquire(pool)

    assert pool.acquire() is None

    first.release()
    assert pool.acquire() is first
    assert pool.acquire() is None


def test_releasing_a_slot_twice_returns_it_once() -> None:
    pool = StagingPool(2)
    slot = _acquire(pool)

    slot.release()
    slot.release()

    assert pool.acquire() is slot
    other = pool.acquire()
    assert other is not None and other is not slot
    assert pool.acquire() is None


def test_a_leaf_whose_shape_changes_is_staged_in_a_buffer_of_its_new_shape() -> None:
    pool = StagingPool(1)
    slot = _acquire(pool)
    _payload().staged(slot).release_staged()

    grown = RecordingPayload(
        observables={"density": torch.ones(1, 1, 4, 4)},
        mesoscopic={"dists": {"F": torch.ones(1, 2, 3, 3)}},
        boundary={"velocity": torch.ones(2)},
    )
    again = _acquire(pool)
    assert again is slot
    staged = grown.staged(again)

    assert _tensor(staged.observables["density"]).shape == (1, 1, 4, 4)
    torch.testing.assert_close(
        _tensor(staged.observables["density"]),
        _tensor(grown.observables["density"]),
        rtol=0,
        atol=0,
    )


@pytest.mark.gpu
def test_a_staged_device_snapshot_is_ordered_on_the_stream_that_made_it() -> None:
    """The copy waits for the kernel that wrote the tensor and the kernel that
    overwrites it afterwards does not reach the buffer, with no synchronization in
    between on the host."""
    device = torch.device("cuda")
    value = torch.arange(1 << 22, dtype=torch.float64, device=device)
    payload = RecordingPayload(observables={"x": value}, mesoscopic={})
    expected = (value * 3.0 + 1.0).cpu()
    pool = StagingPool(1)
    slot = _acquire(pool)

    value.mul_(3.0).add_(1.0)
    staged = payload.staged(slot)
    value.zero_()
    staged.wait_staged()

    buffer = _tensor(staged.observables["x"])
    assert buffer.is_pinned()
    torch.testing.assert_close(buffer, expected, rtol=0, atol=0)
