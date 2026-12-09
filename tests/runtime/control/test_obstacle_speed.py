# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/runtime/control/obstacle_speed.py`: how fast a case's tracks move its
obstacles, read by sampling them, since the grid derivation needs it before a solver
exists."""

from __future__ import annotations

import pytest
from neurde.config.components.runtime_control import RuntimeControlConfig
from neurde.config.tracks import resolve_track_kinds
from neurde.runtime.control.obstacle_speed import peak_obstacle_speeds

CASE = "motion/box_piston"


def _speeds(tracks: dict[str, dict[str, object]], bindings: list[dict[str, str]]):
    control = RuntimeControlConfig.model_validate(
        {"tracks": tracks, "bindings": bindings}
    )
    kinds = resolve_track_kinds({str(t["type"]) for t in tracks.values()}, CASE)
    return peak_obstacle_speeds(control, kinds, spatial_ndim=2)


def _linear(time: str, y1: float) -> dict[str, object]:
    return {"type": "linear", "time": time, "t0": 0.0, "t1": 10.0, "y0": 0.0, "y1": y1}


def test_a_track_that_drives_an_obstacle_is_read_per_clock() -> None:
    speeds = _speeds(
        {
            "face": _linear("physical_time", 5.0),
            "centre": _linear("accepted_step", 30.0),
        },
        [
            {"track": "face", "target": "geometry.piston.params.high.x"},
            {"track": "centre", "target": "obstacles.bullet.pose.center.y"},
        ],
    )

    assert speeds.per_time == pytest.approx(0.5)
    assert speeds.per_step == pytest.approx(3.0)


def test_a_track_that_drives_nothing_an_obstacle_does_not_count() -> None:
    speeds = _speeds(
        {"rate": _linear("physical_time", 50.0)},
        [{"track": "rate", "target": "forcing.params.rate"}],
    )

    assert not speeds


def test_a_track_that_never_ends_has_no_speed_to_read() -> None:
    with pytest.raises(ValueError, match="obstacle_mach"):
        _speeds(
            {"wave": {"type": "sine", "amp": 1.0, "omega": 2.0}},
            [{"track": "wave", "target": "geometry.piston.params.high.x"}],
        )
