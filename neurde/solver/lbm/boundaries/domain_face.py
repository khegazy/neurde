# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The identity of an LBM domain face: ``DomainFaceRef`` and its face helpers.

An LBM condition states a face as a ``(dim, bnd)`` index pair, and the shared config
states it as a :class:`FaceSpec`. This file converts between the two. ``base`` imports
the face iterators, the conditions under ``domain/`` import ``owned_domain_faces``, and
the LBM solver imports ``face_overlays``. A merge into ``base`` would make helpers
import the interface that they serve.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from neurde.config.common.boundary_conditions import FaceSide, FaceSpec
from neurde.io.rollout.geometry_metadata import (
    BoundaryDisplayStyle,
    BoundaryOverlay,
    face_strip_mask,
    style_of,
)
from neurde.solver.lbm.boundaries.boundary_ops import outward_normal_sign

if TYPE_CHECKING:
    from neurde.solver.lbm.boundaries.base import BaseBoundary
    from neurde.solver.lbm.solver import LBMSolver


def face_spec_from_lbm(dim: int, bnd: int, n_spatial_dims: int) -> FaceSpec:
    """
    Convert an LBM ``dimensions`` and ``boundaries`` entry to a :class:`FaceSpec`.

    Args:
        dim: Axis index of the face. A negative index counts from the last axis.
        bnd: Side of the face. 0 is low and 1 is high.
        n_spatial_dims: Number of spatial axes.

    Returns:
        The face, with a non-negative axis.

    Raises:
        ValueError: If ``bnd`` is not 0 or 1.
    """
    axis = dim if dim >= 0 else dim + n_spatial_dims
    if bnd not in (0, 1):
        raise ValueError(f"boundaries entry must be 0 or 1; got {bnd!r}")
    side: FaceSide = "low" if bnd == 0 else "high"
    return FaceSpec(axis=axis, side=side)


@dataclass(frozen=True, slots=True)
class DomainFaceRef:
    """
    Runtime handle of one LBM domain face.

    It pairs the shared :class:`FaceSpec` identity with the movedim index algebra of
    :mod:`boundary_ops` (``dim_idx = axis - n_spatial_dims``).

    Args:
        face: Identity of the face.
        n_spatial_dims: Number of spatial axes of the run.
    """

    face: FaceSpec
    n_spatial_dims: int

    @classmethod
    def from_lbm(cls, dim: int, bnd: int, n_spatial_dims: int) -> DomainFaceRef:
        """
        Build the handle from an LBM ``dimensions`` and ``boundaries`` entry.

        Args:
            dim: Axis index of the face. A negative index counts from the last axis.
            bnd: Side of the face. 0 is low and 1 is high.
            n_spatial_dims: Number of spatial axes.

        Returns:
            The handle of the face.
        """
        return cls(
            face=face_spec_from_lbm(dim, bnd, n_spatial_dims),
            n_spatial_dims=n_spatial_dims,
        )

    @property
    def dim_idx(self) -> int:
        """The axis index of the face counted from the last axis, a negative number."""
        return self.face.axis - self.n_spatial_dims

    @property
    def n_out(self) -> float:
        """The sign of the outward normal along the face axis: +1 high, -1 low."""
        return outward_normal_sign(self.face.boundary_index)

    @property
    def cache_key(self) -> str:
        """A string that names the face in a cache: ``d<axis>_b<boundary index>``."""
        return f"d{self.face.axis}_b{self.face.boundary_index}"


def owned_domain_faces(
    bc: BaseBoundary,
    solver: LBMSolver,
) -> list[DomainFaceRef]:
    """
    List the faces of a condition that this rank owns under domain decomposition.

    Args:
        bc: The condition.
        solver: The solver whose layout decides which global boundaries this rank owns.

    Returns:
        The handle of each owned face.
    """
    return list(bc.iter_owned_face_refs(solver))


def iter_configured_faces(
    dimensions: Sequence[int],
    boundaries: Sequence[int],
    n_spatial_dims: int,
) -> Iterable[DomainFaceRef]:
    """
    Yield a :class:`DomainFaceRef` for each configured ``(dim, bnd)`` pair.

    Args:
        dimensions: Axis index of each face. A negative index counts from the last axis.
        boundaries: Side of each face, parallel to ``dimensions``. 0 is low and 1 is
            high.
        n_spatial_dims: Number of spatial axes.

    Yields:
        The handle of each face, in the order of the pairs.
    """
    for dim, bnd in zip(dimensions, boundaries):
        yield DomainFaceRef.from_lbm(dim, bnd, n_spatial_dims)


def face_overlays(
    boundary: BaseBoundary,
    spatial_grid: Sequence[int],
    *,
    device: torch.device | str | None = None,
) -> list[BoundaryOverlay]:
    """
    Build the surface strips of the faces a condition holds, in its ``DISPLAY`` style.

    A condition with no ``DISPLAY`` style draws in grey under its lowercase class name.

    Args:
        boundary: The condition whose faces to draw.
        spatial_grid: Number of cells along each spatial axis.
        device: Device of the strip masks. ``None`` uses the torch default device.

    Returns:
        One surface overlay, a one-cell-thick strip, for each configured face.
    """
    style = style_of(boundary)
    if style is None:
        style = BoundaryDisplayStyle(
            key=type(boundary).__name__.lower(),
            label=type(boundary).__name__,
            color="#7F7F7F",
        )
    style = replace(style, fill_interior=False)
    return [
        BoundaryOverlay(
            mask=face_strip_mask(
                spatial_grid, axis=ref.face.axis, side=ref.face.side, device=device
            ),
            style=style,
            kind="surface",
        )
        for ref in iter_configured_faces(
            boundary.dimensions, boundary.boundaries, boundary.N_spatial_dims
        )
    ]
