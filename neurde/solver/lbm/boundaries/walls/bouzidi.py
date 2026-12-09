# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Bouzidi interpolated bounce-back: the link fractions and the numeric context.

The momentum and thermal wall conditions call ``bouzidi_link_post_stream``, and the wall
manager builds a :class:`BouzidiContext`. The file sits apart from ``links.py``, which
holds the link geometry. This file binds that geometry to the precision, the lattice and
the halo layout of a solver.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from neurde.runtime.distributed.halo import exchange_halo, strip_halo
from neurde.solver.lbm.boundaries.walls.links import (
    BoundaryLinkSet,
    shift_link_flats_for_halo,
)
from neurde.solver.lbm.stream.interpolation import LagrangeKernel
from neurde.utils.tensor import dtype_tiny

if TYPE_CHECKING:
    from neurde.obstacles.geometry import BaseObstacle
    from neurde.runtime.distributed.layout import DomainDecomposition
    from neurde.solver.lbm.solver import LBMSolver


def validate_bouzidi_halo_widths(
    domain_decomposition: DomainDecomposition | None, *, min_halo: int
) -> None:
    """
    Require enough halo on every sharded axis for the second neighbours of Bouzidi.

    Args:
        domain_decomposition: The layout. ``None`` skips the check.
        min_halo: The smallest halo width, in cells.
    """
    if domain_decomposition is not None:
        domain_decomposition.require_halo(
            min_halo,
            subject="geometry='bouzidi'",
            reason=(
                "Bouzidi needs the second fluid neighbour in the halo, not a halfway "
                "fallback at brick edges."
            ),
        )


@dataclass(frozen=True, slots=True)
class BouzidiContext:
    """
    Solver-bound numeric context for Bouzidi ``q`` and the post-stream apply.

    The intersection geometry runs in float64. The stored
    ``link_fraction`` uses ``dtype``, which is the run's precision when
    :meth:`from_solver` builds the context.

    Args:
        device: The run's device.
        dtype: The precision of the stored link fractions.
        units: Integer link vectors of the lattice, shape ``(Q, D)``.
        domain_decomposition: The layout. ``None`` for an undecomposed grid.
        degree: Degree of the interpolation along the link (`bouzidi_link_post_stream`).
    """

    device: torch.device
    dtype: torch.dtype
    units: torch.Tensor
    domain_decomposition: DomainDecomposition | None
    degree: int = 1

    @classmethod
    def from_solver(cls, solver: LBMSolver, *, degree: int = 1) -> BouzidiContext:
        """
        Build the context from a solver.

        Args:
            solver: The LBM solver.
            degree: Degree of the interpolation along the link.

        Returns:
            The context, in the run's device and precision.
        """
        numeric = solver.context.numeric
        return cls(
            device=numeric.device,
            dtype=numeric.dtype,
            units=solver.lattice.integer_links,
            domain_decomposition=solver.context.layout,
            degree=degree,
        )

    def validate_halo_widths(self) -> None:
        """Check the halo widths against the longest link component of the lattice."""
        units = self.units.to(device=self.device)
        min_halo = max(1, int(units.to(dtype=torch.long).abs().max().item()))
        validate_bouzidi_halo_widths(self.domain_decomposition, min_halo=min_halo)

    def fractions_for(
        self, geometry: BaseObstacle, links: BoundaryLinkSet
    ) -> torch.Tensor:
        """
        Compute the Bouzidi ``q`` of every link of one obstacle geometry.

        The geometry cuts its links in float64 (:meth:`BaseObstacle.link_fractions`).
        The method clamps each fraction to ``(0, 1]`` and stores it in ``dtype``.

        Args:
            geometry: The obstacle geometry.
            links: The fluid-solid links of the obstacle.

        Returns:
            The link fractions, shape ``(n_links,)``, in ``dtype``.

        Raises:
            TypeError: If the geometry does not cut links.
        """  # noqa: DOC502
        if links.is_empty():
            return torch.empty(0, device=self.device, dtype=self.dtype)
        work = torch.float64
        n_dim = len(geometry.spatial_grid)
        nodes = torch.stack(
            torch.unravel_index(links.fluid_flat, tuple(geometry.spatial_grid)), dim=-1
        ).to(device=self.device, dtype=work)
        steps = self.units.to(device=self.device, dtype=work)[links.direction][
            :, :n_dim
        ]
        q = geometry.link_fractions(nodes, steps)
        return q.clamp(min=dtype_tiny(work), max=1.0).to(dtype=self.dtype)

    def assign_fractions(
        self,
        geometry: BaseObstacle,
        links: BoundaryLinkSet,
    ) -> None:
        """
        Write ``links.link_fraction`` and check the halo policy of domain decomposition.

        Args:
            geometry: The obstacle geometry.
            links: The fluid-solid links of the obstacle. The method sets their
                ``link_fraction``.
        """
        links.link_fraction = self.fractions_for(geometry, links)
        self.validate_halo_widths()

    def apply_post_stream(
        self, dist: torch.Tensor, links: BoundaryLinkSet
    ) -> torch.Tensor:
        """
        Apply interpolated bounce-back to the links of the wall.

        See :func:`bouzidi_link_post_stream`.

        Args:
            dist: Populations after the stream, shape ``(B, Q, *grid)``.
            links: The fluid-solid links, with ``link_fraction`` set.

        Returns:
            A new tensor of the shape of ``dist``.
        """
        return bouzidi_link_post_stream(
            dist,
            links,
            lattice_units=self.units.to(device=self.device, dtype=self.dtype),
            degree=self.degree,
            domain_decomposition=self.domain_decomposition,
        )


def bouzidi_link_post_stream(
    dist: torch.Tensor,
    links: BoundaryLinkSet,
    *,
    lattice_units: torch.Tensor,
    degree: int = 1,
    domain_decomposition: DomainDecomposition | None = None,
) -> torch.Tensor:
    """
    Apply interpolated bounce-back to the fluid-solid links after a full-domain stream.

    ``links.link_fraction`` is the wall distance ``q ∈ (0, 1]`` along each link, in
    cells. Consider the population that arrives at the fluid node ``x_f`` after one
    step. Trace it back along its characteristic through a reflection at the wall. It
    left the point ``1 - q`` from the wall, which is ``d = 1 - 2q`` cells from ``x_f``
    along the link. Number the fluid nodes behind ``x_f`` along the link
    ``k = 1, 2, ...``. Then ``k = 0`` is ``x_f``.

    For ``q < 1/2`` that point is among the nodes where the outgoing population was. The
    function reads it there. It uses the Lagrange polynomial of degree *degree* through
    ``k = 0 .. degree`` at ``d``.

    For ``q >= 1/2`` that point lies between ``x_f`` and the wall, outside the nodes.
    The population that reflected from ``x_f`` itself is known. It is the incoming
    population at ``d`` from the unknown at ``x_f``. The function solves for the unknown
    with the polynomial through the unknown and the incoming population at
    ``k = 1 .. degree``.

    Degree 1 is [@Bouzidi2001]. Degree 2
    is their quadratic form ([@Lallemand2003]). The
    weights are `LagrangeKernel.masked_weights`. A node that is solid takes no part. A
    wall in a gap thinner than the stencil causes this. The other nodes interpolate at
    the degree they leave. With none left, the result is halfway bounce-back.

    Args:
        dist: Populations after the stream, shape ``(B, Q, *grid)``.
        links: The fluid-solid links, with ``link_fraction`` set.
        lattice_units: Integer link vectors of the lattice, shape ``(Q, D)``.
        degree: Degree of the Lagrange interpolation along the link.
        domain_decomposition: The layout. When it is enabled, the function exchanges
            halos and works on the padded brick.

    Returns:
        A new tensor of the shape of ``dist``, or ``dist`` itself when ``links`` is
        empty.

    Raises:
        ValueError: If ``links.link_fraction`` is ``None``.
        NotImplementedError: If ``degree`` exceeds 1 under domain decomposition.
    """
    from neurde.solver.lbm.boundaries.mesoscopic_reconstruction import (
        write_links,
    )

    if links.is_empty():
        return dist
    if links.link_fraction is None:
        raise ValueError(
            "bouzidi geometry requires links.link_fraction; "
            "use BouzidiContext.assign_fractions or refresh_bouzidi_fractions"
        )

    dd = domain_decomposition
    work = dist
    work_links = links
    periodic = True
    if dd is not None and dd.enabled:
        if degree > 1:
            raise NotImplementedError(
                "an interpolation degree above 1 on a wall needs the cells behind it "
                "on the rank that owns it; domain decomposition is not supported"
            )
        units_abs = lattice_units.to(dtype=torch.long).abs()
        min_halo = max(1, int(units_abs.max().item()) if units_abs.numel() else 1)
        validate_bouzidi_halo_widths(dd, min_halo=min_halo)
        local_shape = tuple(dist.shape[2:])
        work = exchange_halo(dist, dd)
        work_links, _padded = shift_link_flats_for_halo(
            links, local_shape=local_shape, domain_decomposition=dd
        )
        periodic = False

    spatial_shape = tuple(work.shape[2:])
    at = work_links.offsets(spatial_shape)
    reach = work_links.reach(
        lattice_units.to(device=work.device),
        spatial_shape,
        periodic=periodic,
        depth=degree,
    )
    flat = work.reshape(work.shape[0], -1)
    q = work_links.require_link_fraction().to(dtype=work.dtype)

    near = q < 0.5
    foot = 1.0 - 2.0 * q
    kernel = LagrangeKernel(degree)
    sent_weights = torch.stack(
        kernel.masked_weights(foot, reach.valid_sent.unbind(dim=1)), dim=-1
    )
    returned_weights = torch.stack(
        kernel.masked_weights(foot, reach.valid_returned.unbind(dim=1)), dim=-1
    )
    at_wall = flat[:, at.solid]
    interpolated = sent_weights[:, 0] * at_wall + (
        sent_weights[:, 1:] * flat[:, reach.sent]
    ).sum(dim=-1)
    solved = (
        at_wall - (returned_weights[:, 1:] * flat[:, reach.returned]).sum(dim=-1)
    ) / returned_weights[:, 0]
    out = write_links(work, at.incoming, torch.where(near, interpolated, solved))

    if dd is not None and dd.enabled:
        return strip_halo(out, dd)
    return out


__all__ = [
    "BouzidiContext",
    "bouzidi_link_post_stream",
]
