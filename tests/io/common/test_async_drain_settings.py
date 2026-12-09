# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/io/common/async_drain_settings.py`: the estimate of the writer's drain
time."""

from __future__ import annotations

import pytest
from neurde.config.components.async_drain import AsyncDrainConfig
from neurde.io.common.async_drain_settings import AsyncDrainRateTracker
from pydantic import ValidationError


@pytest.mark.parametrize("writes", [0, 1, 31, 32, 40])
def test_the_estimate_prices_each_item_at_the_rate_the_snapshot_reports(
    writes: int,
) -> None:
    tracker = AsyncDrainRateTracker(AsyncDrainConfig())
    for _ in range(writes):
        tracker.record(0.5)

    assert tracker.estimated_drain_seconds(3) == pytest.approx(
        3 * tracker.snapshot().rate_used_s
    )


def test_a_slow_writer_is_not_priced_at_the_floor_before_the_warm_up_ends() -> None:
    settings = AsyncDrainConfig()
    tracker = AsyncDrainRateTracker(settings)
    tracker.record(2.0)

    assert tracker.estimated_drain_seconds(1) == pytest.approx(2.0)
    assert tracker.estimated_drain_seconds(1) > settings.floor_s_per_item


def test_the_headroom_before_the_job_end_is_one_knob() -> None:
    assert AsyncDrainConfig().margin_s == 240.0
    with pytest.raises(ValidationError, match="extra_s"):
        AsyncDrainConfig.model_validate({"extra_s": 120.0})
