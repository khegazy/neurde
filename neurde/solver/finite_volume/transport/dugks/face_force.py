# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The face-end samples of the force for the DUGKS characteristic force centering.

The interface reconstruction [@Wu2016] uses the force at both ends of the
half-step characteristic ``h = Δt/2``:

    S(x_b, t_n+h)  and  S(x_b - ξ h, t_n).

:func:`peculiar_face_characteristic_source` takes the geometric face end and the MUSCL
departure foot in the peculiar frame of the face. The production setting is
``force_centering=characteristic``.

The file is separate because the functions act on tensors only and hold no solver state.
``face_pass.muscl`` and ``face_pass.forcing`` import them.

References:
    - [@Wu2016]: the characteristic force centering of the interface reconstruction.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from neurde.solver.finite_volume.transport.dugks.face_axis import FaceAxis


def _normal_slope(
    center: Tensor,
    minus: Tensor,
    plus: Tensor,
    *,
    spacing: float,
    limit: Callable[[Tensor, Tensor], Tensor],
) -> Tensor:
    """Return the limited slope along the normal, per unit length."""
    return limit(center - minus, plus - center) / spacing


def face_end_source_extrapolation(
    center: Tensor,
    minus: Tensor,
    plus: Tensor,
    face: FaceAxis,
    *,
    toward_face_sign: float,
    limit: Callable[[Tensor, Tensor], Tensor],
) -> Tensor:
    """
    Reconstruct the source ``S`` at the geometric face from a cell centre.

    Args:
        center: Source ``S`` in the cell that is extrapolated.
        minus: Source in the neighbour below that cell along the normal.
        plus: Source in the neighbour above that cell along the normal.
        face: Face axis. Its ``spacing`` is the cell size along the normal.
        toward_face_sign: ``+1`` for the left cell and ``-1`` for the right cell.
        limit: Slope limiter. It maps the backward and forward differences to one slope
            difference.

    Returns:
        The source at the face, same shape as ``center``.

    Raises:
        ValueError: If ``toward_face_sign`` is not ``+1`` or ``-1``.
    """
    if toward_face_sign not in (1.0, -1.0):
        raise ValueError(f"toward_face_sign must be +1 or -1; got {toward_face_sign!r}")
    spacing = face.spacing
    slope = _normal_slope(center, minus, plus, spacing=spacing, limit=limit)
    return center + toward_face_sign * (0.5 * spacing) * slope


def peculiar_departure_source_sample(
    center: Tensor,
    minus: Tensor,
    plus: Tensor,
    v_face: Tensor,
    face: FaceAxis,
    *,
    half_dt: float | Tensor,
    departure_sign: float,
    limit: Callable[[Tensor, Tensor], Tensor],
) -> Tensor:
    """
    Sample the source ``S`` at the half-step departure point.

    The geometry is that of [@Kallikounis2022, Eq. 47].

    Args:
        center: Source ``S`` in the cell that is sampled.
        minus: Source in the neighbour below that cell along the normal.
        plus: Source in the neighbour above that cell along the normal.
        v_face: Peculiar velocity, shape ``(B, Q, D, *face_spatial)``.
        face: Face axis. Its ``spacing`` is the cell size along the normal.
        half_dt: Half of the step length, ``dt / 2``.
        departure_sign: ``+1`` for the left cell and ``-1`` for the right cell.
        limit: Slope limiter. It maps the backward and forward differences to one slope
            difference.

    Returns:
        The source at the departure point.

    Raises:
        ValueError: If ``departure_sign`` is not ``+1`` or ``-1``.
    """
    spacing = face.spacing
    normal_component = face.normal_axis
    if departure_sign not in (1.0, -1.0):
        raise ValueError(f"departure_sign must be +1 or -1; got {departure_sign!r}")
    slope = _normal_slope(center, minus, plus, spacing=spacing, limit=limit)
    departure = (
        departure_sign * (0.5 * spacing) - half_dt * v_face[:, :, normal_component, ...]
    )
    return center + departure * slope


def upwind_side(v_normal: Tensor, left: Tensor, right: Tensor) -> Tensor:
    """
    Select the side of a face that a node takes, by the sign of its normal velocity.

    A node that moves toward the right takes *left*. A node that moves toward the left
    takes *right*. A node at rest along the normal takes the mean of the two. Such a node
    belongs to a lattice that is at rest along an axis. If it took one side, it would feel
    a gradient across the face as a bias. The step would then not be equivariant under the
    mirror image.

    Args:
        v_normal: Velocity of each node along the face normal.
        left: Value on the side below the face.
        right: Value on the side above the face.

    Returns:
        The value that each node takes, broadcast over the shapes of the inputs.
    """
    return torch.where(
        v_normal > 0,
        left,
        torch.where(v_normal < 0, right, 0.5 * (left + right)),
    )


def peculiar_face_characteristic_source(
    *,
    S_left: Tensor,
    S_right: Tensor,
    S_halo_left: Tensor | None,
    S_halo_right: Tensor | None,
    v_face: Tensor,
    face: FaceAxis,
    v_normal: Tensor,
    half_dt: float | Tensor,
    use_muscl: bool,
    limit: Callable[[Tensor, Tensor], Tensor],
) -> Tensor:
    """
    Combine ``(S_face + S_foot)/2`` on the interface strip, taking the upwind side.

    Without MUSCL, or without halos, both ends collapse to the upwind cell ``S``. That
    matches a piecewise-constant bake-in of the cell force into the bar-plus.

    Args:
        S_left: Source in the cell below the face.
        S_right: Source in the cell above the face.
        S_halo_left: Source in the cell below ``S_left``. ``None`` means no halo.
        S_halo_right: Source in the cell above ``S_right``. ``None`` means no halo.
        v_face: Peculiar velocity, shape ``(B, Q, D, *face_spatial)``.
        face: Face axis. Its ``spacing`` is the cell size along the normal.
        v_normal: Velocity of each node along the face normal.
        half_dt: Half of the step length, ``dt / 2``.
        use_muscl: If true and both halos exist, reconstruct the two ends with the limiter.
        limit: Slope limiter. It maps the backward and forward differences to one slope
            difference.

    Returns:
        The source of each node on the interface strip.
    """
    if use_muscl and S_halo_left is not None and S_halo_right is not None:
        S0_face = face_end_source_extrapolation(
            S_left,
            S_halo_left,
            S_right,
            face,
            toward_face_sign=1.0,
            limit=limit,
        )
        S1_face = face_end_source_extrapolation(
            S_right,
            S_left,
            S_halo_right,
            face,
            toward_face_sign=-1.0,
            limit=limit,
        )
        S0_foot = peculiar_departure_source_sample(
            S_left,
            S_halo_left,
            S_right,
            v_face,
            face,
            half_dt=half_dt,
            departure_sign=1.0,
            limit=limit,
        )
        S1_foot = peculiar_departure_source_sample(
            S_right,
            S_left,
            S_halo_right,
            v_face,
            face,
            half_dt=half_dt,
            departure_sign=-1.0,
            limit=limit,
        )
        S0 = 0.5 * (S0_face + S0_foot)
        S1 = 0.5 * (S1_face + S1_foot)
    else:
        S0, S1 = S_left, S_right
    return upwind_side(v_normal, S0, S1)


__all__ = [
    "face_end_source_extrapolation",
    "peculiar_departure_source_sample",
    "peculiar_face_characteristic_source",
    "upwind_side",
]
