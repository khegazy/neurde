# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for grouped rollout disk-path helpers in ``neurde.io.rollout.layout``."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from neurde.io.rollout.contract import IC_ROOT
from neurde.io.rollout.layout import (
    grouped_disk_path,
    ic_disk_path,
    paired_disk_path,
    stack_field_time_series,
    walk_mesoscopic_paths,
)
from tests.support import strategies as st_k


@pytest.mark.parametrize(
    ("source", "key", "expected"),
    [
        ("dists", "F", "mesoscopic/dists/F"),
        ("mesoscopic", "stability_scale", "mesoscopic/stability_scale"),
        ("observables", "density", "observables/density"),
        ("observables", "time", "time/time"),
        ("observables", "time_index", "time/time_index"),
        ("forcing", "body_force", "forcing/body_force"),
    ],
)
def test_grouped_disk_path(source: str, key: str, expected: str) -> None:
    assert grouped_disk_path(source, key) == expected


@pytest.mark.parametrize("source", ["not_a_dict", "garbage", "states"])
def test_grouped_disk_path_unknown_source_raises(source: str) -> None:
    with pytest.raises(ValueError, match="source dict must be one of"):
        grouped_disk_path(source, "F")


@pytest.mark.parametrize(
    ("source", "key", "expected"),
    [
        ("dists", "F", "initial_conditions/mesoscopic/dists/F"),
        ("observables", "density", "initial_conditions/observables/density"),
        ("observables", "time", "initial_conditions/time/time"),
    ],
)
def test_ic_disk_path(source: str, key: str, expected: str) -> None:
    assert ic_disk_path(source, key) == expected


@pytest.mark.property
@given(first=st_k.disk_path_keys(), second=st_k.disk_path_keys())
def test_the_initial_condition_path_is_the_grouped_path_under_the_ic_root_and_paths_are_unique(
    first: tuple[str, str], second: tuple[str, str]
) -> None:
    assert ic_disk_path(*first) == f"{IC_ROOT}/{grouped_disk_path(*first)}"
    if first != second:
        assert grouped_disk_path(*first) != grouped_disk_path(*second)


@pytest.mark.parametrize(
    ("meso", "expected"),
    [
        pytest.param(
            {"dists": {"F": 1, "G": 2}, "time_scale": 0.5},
            {
                "mesoscopic/dists/F": 1,
                "mesoscopic/dists/G": 2,
                "mesoscopic/time_scale": 0.5,
            },
            id="nested_dists",
        ),
        pytest.param({}, {}, id="empty"),
    ],
)
def test_walk_mesoscopic_paths_flattens_nested_dists(
    meso: dict[str, object], expected: dict[str, object]
) -> None:
    assert dict(walk_mesoscopic_paths(meso)) == expected


def test_paired_disk_path() -> None:
    assert paired_disk_path("observables", "velocity", "pred") == (
        "observables/velocity/pred"
    )
    assert paired_disk_path("dists", "F", "target") == "mesoscopic/dists/F/target"
    with pytest.raises(ValueError, match="Time key"):
        paired_disk_path("observables", "time", "pred")


@pytest.mark.property
@given(frames=st_k.frame_stacks())
def test_stacking_frames_adds_a_batch_and_a_time_axis_in_frame_order(
    frames: list[np.ndarray],
) -> None:
    stacked = stack_field_time_series(frames)

    assert stacked.shape == (1, frames[0].shape[0], len(frames), *frames[0].shape[1:])
    for t, frame in enumerate(frames):
        np.testing.assert_array_equal(stacked[0, :, t], frame)
