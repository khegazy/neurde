# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The acoustic group's analytic field reference
(`simulations/acoustic/reference.py`)."""

from __future__ import annotations

import pytest
import torch
from neurde.reference.group import (
    load_group_field_reference,
    sample_group_field_reference,
)
from simulations.acoustic.reference import sample_field

SMALL_GRID = 64
"""Far short of the Xia sources (around cell 400): fast, and exercises the finite, shape
and background-density checks without a real wave to resolve."""

FULL_GRID = 410
"""Reaches the Xia sources and the layered interface (depth 400)."""


def _coordinates(n: int) -> list[torch.Tensor]:
    axis = torch.arange(n, dtype=torch.float64) + 0.5
    return [axis, axis]


def test_a_homogeneous_case_is_finite_and_at_rest_far_from_its_source():
    out = sample_field(
        _coordinates(SMALL_GRID), 0.01, case_id="xia-homogeneous", gamma=1.4
    )

    assert out is not None
    assert out["density"].shape == (SMALL_GRID, SMALL_GRID)
    assert torch.isfinite(out["density"]).all()
    # the source (reach 8 widths around cell 400) has no support near the corner
    assert out["density"][0, 0] == 1000.0


@pytest.mark.slow
def test_a_layered_case_differs_from_the_homogeneous_one_near_its_interface():
    """Same Ricker source and reference density; the layered case's interface (at depth
    400, just past its source) gives the near field a second layer's impedance the
    homogeneous case has none of."""
    coordinates = _coordinates(FULL_GRID)
    homogeneous = sample_field(coordinates, 0.05, case_id="xia-homogeneous", gamma=1.4)
    layered = sample_field(coordinates, 0.05, case_id="xia-layered", gamma=1.4)

    assert homogeneous is not None and layered is not None
    assert not torch.allclose(homogeneous["density"], layered["density"])


def test_a_field_medium_has_no_closed_form():
    """``xia-marmousi`` reads its medium from files: no `LayeredHalfSpace` for it."""
    assert (
        sample_field(_coordinates(SMALL_GRID), 0.1, case_id="xia-marmousi", gamma=1.4)
        is None
    )


def test_an_unknown_case_id_returns_none():
    assert (
        sample_field(
            _coordinates(SMALL_GRID), 0.1, case_id="not_a_real_case", gamma=1.4
        )
        is None
    )


def test_t_zero_or_earlier_returns_none_through_the_dispatcher():
    """`sample_field` itself does not gate on ``t``; `sample_group_field_reference`
    does, the same as the 1-D line overlay's `sample_group_reference`."""
    assert (
        sample_group_field_reference(
            "acoustic",
            _coordinates(SMALL_GRID),
            0.0,
            case_id="xia-homogeneous",
            gamma=1.4,
        )
        is None
    )


def test_the_acoustic_group_is_found_as_a_field_reference():
    assert load_group_field_reference("acoustic") is not None


def test_a_group_with_no_reference_module_has_no_field_reference():
    assert load_group_field_reference("doubly_periodic") is None


def test_dispatch_matches_calling_sample_field_directly():
    coordinates = _coordinates(SMALL_GRID)
    direct = sample_field(coordinates, 0.01, case_id="xia-homogeneous", gamma=1.4)
    dispatched = sample_group_field_reference(
        "acoustic", coordinates, 0.01, case_id="xia-homogeneous", gamma=1.4
    )

    assert direct is not None and dispatched is not None
    torch.testing.assert_close(direct["density"], dispatched["density"])
