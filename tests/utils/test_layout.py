# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/utils/layout.py`: the layouts of ``(B, C, *spatial)`` tensors."""

from __future__ import annotations

import re

import pytest
import torch
from hypothesis import given
from neurde.utils.layout import (
    TrailingQLayout,
    pack_channel_spatial,
    pack_trailing_q,
    pin_velocity_components,
    spatial_axis,
    unpack_trailing_q,
    validate_velocity_field_axes,
)
from tests.support import strategies as st_k
from tests.support.finite_volume_solver import face_axis


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_spatial_axis_is_the_dim_of_each_physical_axis_in_a_live_tensor(
    rank: int,
) -> None:
    """Physical axis ``a`` of a ``(B, C, *spatial)`` tensor sits at dim ``2 + a``."""
    shape = (5, 7, *(10 * (a + 1) for a in range(rank)))
    assert [shape[spatial_axis(a)] for a in range(rank)] == [
        10 * (a + 1) for a in range(rank)
    ]


@pytest.mark.property
@given(layout=st_k.spatial_field_layouts())
def test_packing_the_trailing_q_axis_is_undone_by_unpacking(
    layout: tuple[torch.Tensor, TrailingQLayout],
) -> None:
    """Pack / unpack is an identity for any batch, spatial rank and ``Q``."""
    x, kind = layout

    packed = pack_trailing_q(x, layout=kind)

    moved = (1,) if kind == "populations" else (1, 2)
    assert packed.shape == tuple(
        n for dim, n in enumerate(x.shape) if dim not in moved
    ) + tuple(x.shape[dim] for dim in moved)
    assert torch.equal(unpack_trailing_q(packed, layout=kind), x)
    if kind == "populations":
        assert torch.equal(pack_channel_spatial(x), packed)


@pytest.mark.parametrize(
    "shape", [(7, 2), (1, 2, 8)], ids=("channels_only", "field_axes")
)
def test_pin_velocity_components_zeros_the_pinned_channel_and_keeps_the_input(
    shape: tuple[int, ...],
) -> None:
    """A 1-D mesh on a 2-component lattice pins channel 1 (dim 1), never a spatial
    column."""
    u = torch.randn(*shape, dtype=torch.float64)
    u[:, 1] = 0.5
    pinned = face_axis(spatial_dim=1, velocity_dim=2, normal_axis=0).pinned_components
    assert pinned == (1,)

    got = pin_velocity_components(u, pinned)

    assert got.shape == u.shape
    assert torch.equal(got[:, 0], u[:, 0])
    assert torch.equal(got[:, 1], torch.zeros_like(got[:, 1]))
    assert torch.all(u[:, 1] == 0.5)


def test_pin_velocity_components_returns_the_input_when_nothing_is_pinned() -> None:
    """A 2-D mesh on a 2-component lattice pins nothing: same object, no copy."""
    u = torch.randn(4, 2, dtype=torch.float64)
    pinned = face_axis(spatial_dim=2, velocity_dim=2, normal_axis=0).pinned_components
    assert pinned == ()
    assert pin_velocity_components(u, pinned) is u


def test_pin_velocity_components_pins_several_channels() -> None:
    u = torch.randn(3, 5, dtype=torch.float64)
    got = pin_velocity_components(u, (3, 4))
    assert torch.equal(got[:, 3:], torch.zeros_like(got[:, 3:]))
    assert torch.equal(got[:, :3], u[:, :3])


@pytest.mark.parametrize("component", [2, -1], ids=("past_the_last", "negative"))
def test_pin_velocity_components_rejects_a_component_outside_the_channels(
    component: int,
) -> None:
    """Bounds are the channel count on dim 1, not the spatial extent on dim -1."""
    u = torch.randn(1, 2, 8, dtype=torch.float64)
    with pytest.raises(ValueError, match="out of range"):
        pin_velocity_components(u, (component,))


def test_a_live_velocity_with_the_full_lattice_dimension_is_accepted() -> None:
    assert validate_velocity_field_axes(torch.zeros(2, 3, 4, 4), velocity_dim=3) is None
    assert validate_velocity_field_axes(torch.zeros(2, 2, 4, 4)) is None


@pytest.mark.parametrize(
    ("shape", "velocity_dim", "match"),
    [
        pytest.param((2, 4), None, "(B, D, *spatial)", id="no_spatial_axis"),
        pytest.param((2, 1, 4, 4), None, "full lattice dimension", id="scalar_channel"),
        pytest.param((2, 2, 4, 4), 3, "velocity_dim=3", id="wrong_channel_count"),
    ],
)
def test_a_velocity_without_the_full_lattice_channels_is_rejected(
    shape: tuple[int, ...], velocity_dim: int | None, match: str
) -> None:
    with pytest.raises(ValueError, match=re.escape(match)):
        validate_velocity_field_axes(torch.zeros(shape), velocity_dim=velocity_dim)
