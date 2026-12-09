# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""One face-normal direction (`neurde/solver/finite_volume/transport/dugks/face_axis.py`)."""

from __future__ import annotations

import pytest
import torch
from hypothesis import given
from neurde.solver.finite_volume.transport.dugks.face_axis import face_normal_dims
from tests.support import strategies as st_k
from tests.support.finite_volume_solver import face_axis


@pytest.mark.property
@given(dim=st_k.spatial_dimensions(), extra=st_k.leading_axes())
def test_the_face_normal_dims_count_the_spatial_axes_from_the_end(
    dim: int, extra: int
) -> None:
    """Whatever leads the grid axes of a tensor (a batch and nodes, or a batch, the
    components of a vector population and nodes) the face normal of axis ``a`` is the
    ``a``-th of the trailing spatial axes."""
    counts = [3 + i for i in range(dim)]

    tensor = torch.zeros(1, *[2] * (1 + extra), *counts)
    for axis, normal_dim in enumerate(face_normal_dims(dim)):
        assert tensor.shape[normal_dim] == counts[axis]


@pytest.mark.property
@given(dims=st_k.face_axis_dims())
def test_the_face_axis_indices_follow_from_the_dimensions(
    dims: st_k.FaceAxisDims,
) -> None:
    """The normal velocity channel is the normal axis, the tangents are the other
    spatial axes, and the channels beyond the spatial dimension (the frozen y-velocity
    of a 1D mesh on D2Q16) are pinned."""
    face = face_axis(
        spatial_dim=dims.spatial_dim,
        velocity_dim=dims.velocity_dim,
        normal_axis=dims.normal_axis,
    )

    spatial = tuple(range(dims.spatial_dim))
    assert face.normal_axis == dims.normal_axis
    assert face.tangent_axes == tuple(a for a in spatial if a != dims.normal_axis)
    assert face.n_tangent == dims.spatial_dim - 1
    assert face.pinned_components == tuple(range(dims.spatial_dim, dims.velocity_dim))
    assert face.storage_normal_dim == dims.normal_axis - dims.spatial_dim


@pytest.mark.parametrize(
    ("spatial_dim", "velocity_dim", "normal_axis", "tangents", "pinned"),
    [
        (1, 2, 0, (), (1,)),
        (2, 2, 0, (1,), ()),
        (2, 2, 1, (0,), ()),
        (3, 3, 2, (0, 1), ()),
    ],
    ids=("1d-on-d2q16", "2d-x-face", "2d-y-face", "3d-z-face"),
)
def test_the_face_axis_of_the_solvers_dimensions(
    spatial_dim: int,
    velocity_dim: int,
    normal_axis: int,
    tangents: tuple[int, ...],
    pinned: tuple[int, ...],
) -> None:
    face = face_axis(
        spatial_dim=spatial_dim, velocity_dim=velocity_dim, normal_axis=normal_axis
    )

    assert face.tangent_axes == tangents
    assert face.pinned_components == pinned


@pytest.mark.parametrize(
    "spacings", [(-0.1, 0.2), (0.0, 0.2)], ids=("negative", "zero")
)
def test_a_non_positive_tangent_spacing_is_rejected(
    spacings: tuple[float, ...],
) -> None:
    with pytest.raises(ValueError, match="tangent_spacings must be > 0"):
        face_axis(
            spatial_dim=3, velocity_dim=3, normal_axis=0, tangent_spacings=spacings
        )


def test_a_non_positive_normal_spacing_is_rejected() -> None:
    with pytest.raises(ValueError, match="spacing must be > 0"):
        face_axis(spatial_dim=2, velocity_dim=2, normal_axis=0, spacing=0.0)
