# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The layouts of the ``(B, C, *spatial)`` tensors of a run, and the moves between them.

Every layer that reads a tensor by axis uses these names, so the file imports only torch
and sits in the lowest layer. The obstacles, the closures, the forcing laws, the
boundary configuration and the finite-volume face pass import it.

The file holds the names of the physical axes and the dim of each one. It holds the
population channel that lattice weights broadcast on. It holds the velocity channels
that a lower-dimensional mesh pins, and the check that a live velocity has the full
lattice channel count. It also holds the face of a field and the trailing-channel
packing of the finite-volume reconstruction engines.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch

TrailingQLayout = Literal["populations", "velocity"]

SPATIAL_AXIS_NAMES: tuple[str, ...] = ("x", "y", "z")
"""The names of the physical axes, in the order of ``discretization.spatial.grid``."""


def component_axis_index(label: str) -> int:
    """
    Return the index of the physical axis that a label names.

    The caller validates the label at compose time.

    Args:
        label: The axis name, ``x``, ``y`` or ``z``.

    Returns:
        The index of the axis in ``SPATIAL_AXIS_NAMES``.
    """
    return SPATIAL_AXIS_NAMES.index(label)


def spatial_axis(axis: int) -> int:
    """
    Return the dim of a physical axis in a live ``(B, C, *spatial)`` tensor.

    The axes ``x``, ``y`` and ``z`` follow the order of ``discretization.spatial.grid``.

    Args:
        axis: The index of the physical axis.

    Returns:
        The dimension that holds the axis, which is ``2 + axis``.
    """
    return 2 + axis


def broadcast_weights_on_channel(
    field: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """
    Broadcast lattice weights onto the population channel axis.

    Args:
        field: A tensor of shape ``(B, C, *spatial)``. Only its rank is used.
        weights: One lattice weight for each population.

    Returns:
        A view of *weights* shaped ``(1, Q, 1, ...)``, with one trailing 1 for each
        spatial axis of *field*.
    """
    spatial_ndim = field.ndim - 2
    view_shape = (1, -1, *([1] * spatial_ndim))
    return weights.view(*view_shape)


def pin_velocity_components(
    velocity: torch.Tensor,
    pinned_components: Sequence[int],
) -> torch.Tensor:
    """
    Zero the lattice velocity channels that have no spatial axis.

    On a ``D``-component lattice used by a ``spatial_dim``-dimensional mesh, the
    channels ``range(spatial_dim, D)`` must stay at zero. A 1D mesh on D2Q16 pins
    channel 1. The function does not change its input.

    Args:
        velocity: A live velocity, shape ``(B, D, *spatial)``.
        pinned_components: The channel indices to zero. Each is in ``[0, D)``.

    Returns:
        *velocity* itself when ``pinned_components`` is empty, otherwise a clone with
        those channels zero.

    Raises:
        ValueError: If a pinned index is out of range for the number of velocity
            channels.
    """
    components = list(pinned_components)
    if not components:
        return velocity
    n_comp = velocity.shape[1]
    if min(components) < 0 or max(components) >= n_comp:
        raise ValueError(
            f"pinned_components {tuple(components)} out of range for velocity with "
            f"{n_comp} velocity components (shape {tuple(velocity.shape)})"
        )
    u = velocity.clone()
    for k in components:
        u[:, k, ...] = 0.0
    return u


def normal_boundary_slice(
    tensor: torch.Tensor, normal_dim: int, side: str
) -> torch.Tensor:
    """
    Select the low or the high face of a tensor along a dimension.

    The low face is index 0 and the high face is index -1.

    Args:
        tensor: The tensor to slice.
        normal_dim: The dimension normal to the face.
        side: ``low`` or ``high``.

    Returns:
        The face, with *normal_dim* removed.

    Raises:
        ValueError: If *side* is neither ``low`` nor ``high``.
    """
    if side not in ("low", "high"):
        raise ValueError(f"side must be 'low' or 'high'; got {side!r}")
    return tensor.select(normal_dim, 0 if side == "low" else -1)


def pack_trailing_q(
    x: torch.Tensor,
    *,
    layout: TrailingQLayout = "populations",
) -> torch.Tensor:
    """
    Pack live tensors into the layout of the finite-volume trailing-Q reconstruction.

    With ``layout="populations"`` the shape ``(B, Q, *spatial)`` becomes
    ``(B, *spatial, Q)``. With ``layout="velocity"`` the shape ``(B, Q, D, *spatial)``
    becomes ``(B, *spatial, Q, D)``. Rank alone cannot tell a 1D velocity
    ``(B, Q, D, X)`` from 2D populations ``(B, Q, X, Y)``, so callers pass ``layout``
    explicitly.

    Args:
        x: The live tensor.
        layout: ``populations`` or ``velocity``. Default ``populations``.

    Returns:
        The packed tensor, a view of *x*.

    Raises:
        ValueError: If the rank of *x* is below 3, or below 4 for ``velocity``, or if
            *layout* is unknown.
    """
    if x.ndim < 3:
        raise ValueError(
            f"pack_trailing_q expects rank >= 3; got rank {x.ndim} shape {tuple(x.shape)}"
        )
    if layout == "populations":
        return x.movedim(1, -1)
    if layout == "velocity":
        if x.ndim < 4:
            raise ValueError(
                "velocity layout expects rank >= 4 (B, Q, D, *spatial); "
                f"got shape {tuple(x.shape)}"
            )
        return x.movedim((1, 2), (-2, -1))
    raise ValueError(f"layout must be 'populations' or 'velocity'; got {layout!r}")


def unpack_trailing_q(
    x: torch.Tensor,
    *,
    layout: TrailingQLayout = "populations",
) -> torch.Tensor:
    """
    Unpack the trailing-Q engine layout back to the live layout.

    The function is the inverse of :func:`pack_trailing_q` for the same ``layout``.

    Args:
        x: The packed tensor.
        layout: ``populations`` or ``velocity``. Default ``populations``.

    Returns:
        The live tensor, a view of *x*.

    Raises:
        ValueError: If *layout* is unknown.
    """
    if layout == "populations":
        return x.movedim(-1, 1)
    if layout == "velocity":
        return x.movedim((-2, -1), (1, 2))
    raise ValueError(f"layout must be 'populations' or 'velocity'; got {layout!r}")


def pack_channel_spatial(x: torch.Tensor) -> torch.Tensor:
    """
    Move the channel axis of a live tensor to the end.

    Args:
        x: A live tensor, shape ``(B, C, *spatial)``.

    Returns:
        The tensor shaped ``(B, *spatial, C)``, a view of *x*.

    Raises:
        ValueError: If the rank of *x* is below 3.
    """
    if x.ndim < 3:
        raise ValueError(
            f"pack_channel_spatial expects rank >= 3; got rank {x.ndim} "
            f"shape {tuple(x.shape)}"
        )
    return x.movedim(1, -1)


def validate_velocity_field_axes(
    velocity: torch.Tensor,
    *,
    velocity_dim: int | None = None,
) -> None:
    """
    Require a live velocity ``(B, D, *spatial)`` with the full lattice ``D``.

    The function rejects scalar-channel storage ``(B, 1, *spatial)``. Store such a field
    as ``(B, *spatial)``.

    Args:
        velocity: The live velocity.
        velocity_dim: The required number of velocity channels. With ``None`` the
            function only rejects a single channel.

    Raises:
        ValueError: If the rank is below 3, or the channel count differs from
            *velocity_dim*, or it is 1 when *velocity_dim* is ``None``.
    """
    shape = tuple(velocity.shape)
    if velocity.ndim < 3:
        raise ValueError(
            f"velocity must be shaped (B, D, *spatial); got rank {velocity.ndim} "
            f"shape {shape}"
        )
    n_comp = velocity.shape[1]
    if velocity_dim is not None:
        if n_comp != velocity_dim:
            raise ValueError(
                f"velocity axis C must be velocity_dim={velocity_dim}; "
                f"got {n_comp} shape {shape}"
            )
    elif n_comp == 1:
        raise ValueError(
            "velocity must carry full lattice dimension on axis C; "
            f"got C=1 shape {shape}"
        )
