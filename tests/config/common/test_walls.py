# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.config.common.walls`: what a wall may say about its interpolation."""

from __future__ import annotations

import pytest
from neurde.config.common.walls import WallConditionConfig
from pydantic import ValidationError


def test_a_bouzidi_wall_takes_an_interpolation_degree_of_one_to_three() -> None:
    assert WallConditionConfig().interpolation_degree == 1
    for degree in (1, 2, 3):
        wall = WallConditionConfig(geometry="bouzidi", interpolation_degree=degree)
        assert wall.interpolation_degree == degree


@pytest.mark.parametrize("degree", [0, 4])
def test_an_interpolation_degree_outside_one_to_three_is_refused(degree: int) -> None:
    with pytest.raises(ValidationError):
        WallConditionConfig(geometry="bouzidi", interpolation_degree=degree)


def test_a_halfway_wall_has_no_interpolation_to_raise_the_degree_of() -> None:
    with pytest.raises(ValidationError, match="geometry: bouzidi"):
        WallConditionConfig(geometry="halfway", interpolation_degree=2)


def test_the_ladd_correction_is_refused_on_a_grad_wall() -> None:
    """A ``grad`` wall has no bounce-back for the correction to follow, and the solver
    would drop the flag without a word."""
    assert WallConditionConfig(apply_ladd_correction=True).apply_ladd_correction

    with pytest.raises(ValidationError, match="reconstruction: halfway"):
        WallConditionConfig(reconstruction="grad", apply_ladd_correction=True)


@pytest.mark.parametrize(
    ("wall", "message"),
    [
        ({"geometry": "bouzidi"}, "staircase"),
        ({"thermal": "robin", "reaction_rate": 0.1}, "Robin"),
        ({"magnetic": "conducting"}, "magnetic population"),
    ],
)
def test_a_grad_wall_this_staircase_cannot_hold_is_refused(
    wall: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        WallConditionConfig(reconstruction="grad", **wall)  # ty: ignore[invalid-argument-type]


def test_a_magnetic_wall_is_bounced_back_over_halfway_links() -> None:
    with pytest.raises(ValidationError, match="halfway"):
        WallConditionConfig(magnetic="conducting", geometry="bouzidi")
