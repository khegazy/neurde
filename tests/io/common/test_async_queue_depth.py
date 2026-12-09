# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Async writer queue depth (`neurde.io.common`): the cap, the minimum and the IOConfig
rules."""

from neurde.config.components.io import IOConfig
from neurde.io.common import (
    fixed_async_queue_depth_from_io,
    queue_depth_from_io_config,
    queue_depth_from_item_bytes,
)


def test_queue_depth_respects_cap_and_minimum() -> None:
    d = queue_depth_from_item_bytes(
        1_000_000,
        0.1,
        basis="available",
        depth_cap=8,
    )
    assert d >= 2
    assert d <= 8


def test_queue_depth_from_io_config_fixed_and_memory() -> None:
    assert fixed_async_queue_depth_from_io(IOConfig(async_queue_depth=6)) == 6
    assert (
        queue_depth_from_io_config(IOConfig(async_queue_depth=3), payload_bytes=1) == 3
    )
    d = queue_depth_from_io_config(
        IOConfig(async_queue_memory_fraction=0.01, async_queue_depth=-1),
        payload_bytes=10_000_000,
    )
    assert d >= 2
