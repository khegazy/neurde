# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Face-end and departure-foot force sources
(`neurde/solver/finite_volume/transport/dugks/face_force.py`)."""

from __future__ import annotations

import torch
from neurde.solver.finite_volume.transport.dugks.face_axis import FaceAxis
from neurde.solver.finite_volume.transport.dugks.face_force import (
    face_end_source_extrapolation,
    peculiar_departure_source_sample,
    peculiar_face_characteristic_source,
    upwind_side,
)
from tests.support.finite_volume_solver import face_axis


def _identity_limit(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 0.5 * (a + b)


def _strip_face() -> FaceAxis:
    return face_axis(
        spatial_dim=1,
        velocity_dim=1,
        normal_axis=0,
        spacing=1.0,
    )


def test_peculiar_face_without_muscl_is_upwind_cell() -> None:
    S_L = torch.full((1, 2, 4), 1.0, dtype=torch.float64)
    S_R = torch.full((1, 2, 4), 3.0, dtype=torch.float64)
    v = torch.zeros(1, 2, 1, 4, dtype=torch.float64)
    v[:, 0, 0] = 1.0
    v[:, 1, 0] = -1.0
    v_normal = v[:, :, 0]
    out = peculiar_face_characteristic_source(
        S_left=S_L,
        S_right=S_R,
        S_halo_left=None,
        S_halo_right=None,
        v_face=v,
        face=_strip_face(),
        v_normal=v_normal,
        half_dt=0.1,
        use_muscl=False,
        limit=_identity_limit,
    )
    expected = torch.where(v_normal > 0, S_L, S_R)
    torch.testing.assert_close(out, expected)


def test_a_node_at_rest_along_the_normal_takes_the_mean_of_the_two_sides() -> None:
    """Neither side is upwind of a node that does not cross the face: taking the left one
    would make the step lean on one side, and the mirror image of a state would not step
    to the mirror image of its step."""
    S_L = torch.full((1, 3, 2), 1.0, dtype=torch.float64)
    S_R = torch.full((1, 3, 2), 3.0, dtype=torch.float64)
    v_normal = torch.tensor([1.0, 0.0, -1.0], dtype=torch.float64).view(1, 3, 1)

    out = upwind_side(v_normal, S_L, S_R)

    assert out[0, :, 0].tolist() == [1.0, 2.0, 3.0]


def test_peculiar_face_muscl_differs_from_upwind_on_gradient() -> None:
    face = _strip_face()
    # Linear ramp in the normal strip: m1=0, L=1, R=2, p2=3
    S_m1 = torch.zeros(1, 1, 3, dtype=torch.float64)
    S_L = torch.ones(1, 1, 3, dtype=torch.float64)
    S_R = torch.full((1, 1, 3), 2.0, dtype=torch.float64)
    S_p2 = torch.full((1, 1, 3), 3.0, dtype=torch.float64)
    v = torch.ones(1, 1, 1, 3, dtype=torch.float64)
    v_normal = torch.ones(1, 1, 3, dtype=torch.float64)
    out = peculiar_face_characteristic_source(
        S_left=S_L,
        S_right=S_R,
        S_halo_left=S_m1,
        S_halo_right=S_p2,
        v_face=v,
        face=face,
        v_normal=v_normal,
        half_dt=0.25,
        use_muscl=True,
        limit=_identity_limit,
    )
    face_end = face_end_source_extrapolation(
        S_L, S_m1, S_R, face, toward_face_sign=1.0, limit=_identity_limit
    )
    foot = peculiar_departure_source_sample(
        S_L,
        S_m1,
        S_R,
        v,
        face,
        half_dt=0.25,
        departure_sign=1.0,
        limit=_identity_limit,
    )
    torch.testing.assert_close(out, 0.5 * (face_end + foot))
    assert not torch.allclose(out, S_L)
