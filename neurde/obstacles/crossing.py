# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Where a link first meets the surface of a solid: the kernels behind ``link_fractions``.

A link is a segment from a fluid node along a lattice step. Its fraction is the distance
from the node to the wall, over the length of the step. Each obstacle composes its
fraction from the kernels here: a ball (a disk or a sphere), a polygon, and the end caps
of an extrusion. The file is apart from ``geometry.py``, which holds the obstacles,
because the kernels are tensor functions of nodes and steps that no obstacle owns, and
a ``Cylinder`` and an ``Airfoil`` share the extrusion.

All kernels run in float64 and take nodes and steps in cells, shape ``(n, D)``. A kernel
returns the smallest ``t`` in ``(0, 1]`` at which ``node + t * step`` meets the surface,
and ``math.inf`` for a link that meets none.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from neurde.constants import BOUZIDI_CAP_SLACK
from neurde.utils.tensor import dtype_eps

HALFWAY = 0.5
"""The fraction of a link that meets no surface, and of a wall on a face of a cell."""

type Window = tuple[float, float]
"""
The extent of an extrusion along the third axis: its centre and its half length, in cells.
"""


def halfway_where_none(first: torch.Tensor) -> torch.Tensor:
    """
    Return the first crossings, with :data:`HALFWAY` for a link that meets no surface.

    Args:
        first: The first crossing of each link, ``math.inf`` for none.

    Returns:
        The fractions, of the shape of ``first``.
    """
    return torch.where(torch.isfinite(first), first, torch.full_like(first, HALFWAY))


def _cross2d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return the z component of the cross product of 2-D vectors on the last axis."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def ball_crossing(
    nodes: torch.Tensor,
    steps: torch.Tensor,
    centre: torch.Tensor,
    radius: float,
    window: Window | None = None,
) -> torch.Tensor:
    """
    Return where each link first meets a ball, the disk or the sphere of ``centre``.

    The ball has as many axes as ``centre`` has values. A disk in the first two axes
    that a 3-D link crosses is a cylinder along the third axis. The crossing solves
    ``|node + t step - centre|**2 = radius**2`` for ``t``. A link along the axis of
    that cylinder meets no lateral surface.

    Args:
        nodes: The fluid nodes, shape ``(n, D)``, in cells.
        steps: The link vectors, shape ``(n, D)``.
        centre: The centre of the ball, shape ``(k,)`` with ``k <= D``, in cells.
        radius: The radius of the ball, in cells.
        window: The extent along the third axis that bounds a cylinder. ``None`` leaves
            the surface unbounded.

    Returns:
        The first ``t`` in ``(0, 1]`` of each link, shape ``(n,)``. ``math.inf`` if the
        link meets no surface.
    """
    k = centre.numel()
    gap = nodes[:, :k] - centre
    along = steps[:, :k]
    a = (along * along).sum(dim=-1)
    b = 2.0 * (gap * along).sum(dim=-1)
    c = (gap * gap).sum(dim=-1) - radius**2
    discriminant = b * b - 4.0 * a * c
    root = torch.sqrt(discriminant.clamp(min=0.0))
    # A link along the axis of a cylinder has a = b = 0: both roots are 0 and neither counts.
    twice_a = 2.0 * torch.where(a > 0.0, a, torch.ones_like(a))
    t = torch.stack([(-b - root) / twice_a, (-b + root) / twice_a], dim=-1)
    valid = (discriminant >= 0.0)[:, None] & (t > 0.0) & (t <= 1.0)
    if window is not None:
        centre_z, half = window
        height = nodes[:, 2:3] + t * steps[:, 2:3]
        valid &= (height - centre_z).abs() <= half + BOUZIDI_CAP_SLACK
    return torch.where(valid, t, torch.full_like(t, math.inf)).amin(dim=-1)


def polygon_crossing(
    nodes: torch.Tensor,
    steps: torch.Tensor,
    outline: torch.Tensor,
    window: Window | None = None,
    *,
    chunk: int = 256,
) -> torch.Tensor:
    """
    Return where each link first meets an edge of a closed polygon.

    The polygon lies in the first two axes. The link and the edge meet where ``node + t step = vertex + s edge`` with ``s`` in
    ``[0, 1]``. A link parallel to an edge meets none of it. The links go in chunks, so
    that the ``(links, edges)`` tables stay small.

    Args:
        nodes: The fluid nodes, shape ``(n, D)``, in cells.
        steps: The link vectors, shape ``(n, D)``.
        outline: The vertices of the polygon, shape ``(M, 2)``, in cells. The last vertex
            joins the first.
        window: The extent along the third axis that bounds a prism. ``None`` leaves the
            surface unbounded.
        chunk: The number of links in one table.

    Returns:
        The first ``t`` in ``(0, 1]`` of each link, shape ``(n,)``. ``math.inf`` if the
        link meets no edge.
    """
    eps = dtype_eps(nodes.dtype)
    edge = outline.roll(-1, dims=0) - outline
    edge_length = torch.linalg.norm(edge, dim=-1)
    first = torch.full(
        (nodes.shape[0],), math.inf, device=nodes.device, dtype=nodes.dtype
    )
    for start in range(0, nodes.shape[0], chunk):
        rows = slice(start, start + chunk)
        xy, ex = nodes[rows, None, :2], steps[rows, None, :2]
        gap = outline[None] - xy
        den = _cross2d(ex, edge[None])
        parallel = den.abs() <= eps * torch.linalg.norm(ex, dim=-1) * edge_length
        safe = torch.where(parallel, torch.ones_like(den), den)
        along_link = _cross2d(gap, edge[None]) / safe
        along_edge = _cross2d(gap, ex) / safe
        valid = (
            ~parallel
            & (along_link > 0.0)
            & (along_link <= 1.0)
            & (along_edge >= -eps)
            & (along_edge <= 1.0 + eps)
        )
        if window is not None:
            centre_z, half = window
            height = nodes[rows, None, 2] + along_link * steps[rows, None, 2]
            valid &= (height - centre_z).abs() <= half + BOUZIDI_CAP_SLACK
        first[rows] = torch.where(
            valid, along_link, torch.full_like(along_link, math.inf)
        ).amin(dim=-1)
    return first


def extrusion_fractions(
    lateral: torch.Tensor,
    nodes: torch.Tensor,
    steps: torch.Tensor,
    contains: Callable[[torch.Tensor], torch.Tensor],
    window: Window | None,
) -> torch.Tensor:
    """
    Return the link fractions of a profile extruded along the third axis.

    The wall is the lateral surface, and the two end caps of ``window`` when it is set.
    A link meets a cap where it reaches the plane of the cap inside the profile. The
    fraction is the first of the lateral crossing and the caps. A link that meets no
    surface gets :data:`HALFWAY`, and so does a link whose fluid node lies inside the
    solid. Such a node is a cell that a cleanup of the mask cleared, so the link has no
    wall to measure.

    Args:
        lateral: The first crossing of each link with the lateral surface, shape
            ``(n,)``, ``math.inf`` for none.
        nodes: The fluid nodes, shape ``(n, D)``, in cells.
        steps: The link vectors, shape ``(n, D)``.
        contains: Whether each point of the profile plane, shape ``(m, 2)``, lies inside
            the profile. It returns a boolean tensor of shape ``(m,)``.
        window: The extent along the third axis. ``None`` leaves the extrusion open, as
            on a 2-D grid or for an unbounded span.

    Returns:
        The fractions, shape ``(n,)``.
    """
    first = lateral
    if window is not None:
        centre_z, half = window
        rise = steps[:, 2]
        moves = rise != 0.0
        safe_rise = torch.where(moves, rise, torch.ones_like(rise))
        for cap in (centre_z - half, centre_z + half):
            reach = (cap - nodes[:, 2]) / safe_rise
            landing = nodes[:, :2] + reach[:, None] * steps[:, :2]
            on_cap = moves & (reach > 0.0) & (reach <= 1.0) & contains(landing)
            first = torch.where(on_cap & (reach < first), reach, first)
    fractions = halfway_where_none(first)
    buried = contains(nodes[:, :2])
    if window is not None:
        buried &= (nodes[:, 2] - window[0]).abs() <= window[1]
    return torch.where(buried, torch.full_like(fractions, HALFWAY), fractions)
