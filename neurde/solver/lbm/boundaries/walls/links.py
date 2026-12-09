# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Fluid–solid link extraction for LBM bounce-back and wall reconstruction.

The wall conditions, the wall manager and the Bouzidi code import
:class:`BoundaryLinkSet`. The set depends on masks and on the lattice only, not on a
solver or a wall policy. All of them can therefore share it.

The functions classify links with the integer ``lattice.links`` (the streaming
topology). They do not use the possibly shifted continuum velocities in
``lattice.velocities``. The opposite direction of a link is the unique partner that
satisfies ``units[j] == -units[i]``.

References:
    - [@Ladd1994]: the bounce-back link.
    - [@Bouzidi2001]: the interpolated bounce-back of a link cut by a curved wall.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Any

import torch

from neurde.lattice.lattice import opposite_direction_indices
from neurde.runtime.distributed.layout import DomainDecomposition

if TYPE_CHECKING:
    pass


@dataclass(frozen=True, slots=True)
class LinkOffsets:
    """
    Each link's populations as positions in ``dist.reshape(..., Q * cells)``.

    A position is the channel times the number of cells, plus the cell. A wall reads and
    writes the populations of all its links at once through these positions. It does not
    work a channel at a time.

    Args:
        solid: Positions, shape ``(n,)``, of the outgoing channel at the solid
            neighbour: what the fluid node sent.
        fluid: Positions, shape ``(n,)``, of the outgoing channel at the fluid node.
        incoming: Positions, shape ``(n,)``, of the opposite channel at the fluid node:
            what the wall hands back.
    """

    solid: torch.Tensor
    fluid: torch.Tensor
    incoming: torch.Tensor


@dataclass(frozen=True, slots=True)
class LinkReach:
    """
    The cells behind each fluid node of a link, along the link, as populations to read.

    Column ``k - 1`` is the node ``x_f - k e`` for ``k = 1 .. depth``. Here ``x_f`` is
    the fluid node and ``e`` is the link. The cells come in two forms that an
    interpolating wall reads (see `bouzidi_link_post_stream`).

    Args:
        sent: Positions, shape ``(n, depth)``, of the outgoing channel at
            ``x_f - (k - 1) e``. After the stream that is what ``x_f - k e`` sent along
            the link.
        returned: Positions, shape ``(n, depth)``, of the incoming channel at
            ``x_f - k e``. It is what the node ``x_f - (k - 1) e`` sent back along the
            link.
        valid_sent: Whether the node ``x_f - k e`` (column ``k``) is fluid, so that its
            outgoing population is one, shape ``(n, depth + 1)``. Column 0 is the fluid
            node itself.
        valid_returned: Whether the node ``x_f - (k - 1) e`` (column ``k``) is fluid, so
            that what it sent back is a population, shape ``(n, depth + 1)``. Column 0
            is a placeholder (true).
    """

    sent: torch.Tensor
    returned: torch.Tensor
    valid_sent: torch.Tensor
    valid_returned: torch.Tensor


@dataclass
class BoundaryLinkSet:
    """
    Static fluid→solid streaming links for one solid geometry.

    For each stored link, a post-collision population at a fluid node that streams along
    ``direction`` would enter the solid. After a full-domain stream, the unknown
    incoming population at the fluid node in ``opposite`` is recovered from the solid
    neighbour (halfway bounce-back). The set does not change after it is built. A pose
    that moves makes a new one.

    Args:
        fluid_mask: Spatial boolean mask of the fluid cells that take part in at least
            one link.
        direction: Outgoing (fluid→solid) channel indices, shape ``(N_links,)``.
        opposite: Incoming channels to reconstruct at the fluid nodes, shape
            ``(N_links,)``.
        fluid_flat: Raveled fluid-node indices, shape ``(N_links,)``.
        solid_flat: Raveled solid-neighbour indices, shape ``(N_links,)``.
        link_fraction: Mid-link fractions in ``(0, 1]``, shape ``(N_links,)``, for
            interpolated bounce-back. ``None`` means halfway (0.5).
        normal: Discrete outward normals (solid←fluid), shape ``(N_links, D)``. ``None``
            when unknown.
        solid_flat_mask: Boolean mask of the solid cells that the links were extracted
            from, shape ``(cells,)``. ``None`` when that is not known (the padded brick
            of a decomposed domain). Every cell counts as fluid then.

    Attributes:
        built: What a wall derives from the set once (`offsets`, `reach`), by what the
            result depends on.
    """

    fluid_mask: torch.Tensor
    direction: torch.Tensor
    opposite: torch.Tensor
    fluid_flat: torch.Tensor
    solid_flat: torch.Tensor
    link_fraction: torch.Tensor | None = None
    normal: torch.Tensor | None = None
    solid_flat_mask: torch.Tensor | None = None
    built: dict[tuple[object, ...], Any] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def require_link_fraction(self) -> torch.Tensor:
        """
        Return the mid-link fractions, or raise an error for a halfway link set.

        Returns:
            The fractions, shape ``(N_links,)``.

        Raises:
            ValueError: If ``link_fraction`` is ``None``.
        """
        if self.link_fraction is None:
            raise ValueError("this link set has no link fractions (halfway links)")
        return self.link_fraction

    @property
    def n_links(self) -> int:
        """The number of links in the set."""
        return self.direction.numel()

    def is_empty(self) -> bool:
        """
        Tell whether the set has no link.

        Returns:
            True when the set holds no link.
        """
        return self.n_links == 0

    def offsets(self, spatial_shape: tuple[int, ...]) -> LinkOffsets:
        """
        Return the positions of the links in a population field.

        Args:
            spatial_shape: Number of cells along each spatial axis of the field.

        Returns:
            The positions. The set computes them once for each shape.
        """
        key = ("offsets", spatial_shape)
        if key not in self.built:
            cells = math.prod(spatial_shape)
            self.built[key] = LinkOffsets(
                solid=self.direction * cells + self.solid_flat,
                fluid=self.direction * cells + self.fluid_flat,
                incoming=self.opposite * cells + self.fluid_flat,
            )
        return self.built[key]

    def reach(
        self,
        units: torch.Tensor,
        spatial_shape: tuple[int, ...],
        *,
        periodic: bool,
        depth: int,
    ) -> LinkReach:
        """
        Return the *depth* nodes behind each fluid node, along its link.

        An open grid that has none of them there is an error, found once. The padded
        brick of a decomposed domain can be too thin for the stencil.

        Args:
            units: Integer link vectors of the lattice, shape ``(Q, D)``.
            spatial_shape: Number of cells along each spatial axis.
            periodic: Whether the grid wraps.
            depth: Number of nodes to take behind each fluid node.

        Returns:
            The positions and the fluid flags of the nodes. The set computes them once
            for each argument tuple.

        Raises:
            RuntimeError: If a node behind a link leaves the padded brick.
        """
        key = ("reach", spatial_shape, periodic, depth)
        if key not in self.built:
            cells = math.prod(spatial_shape)
            step = units[self.direction].to(dtype=torch.long)
            solid = self.solid_flat_mask
            chain = [self.fluid_flat]
            for k in range(1, depth + 1):
                node, inside = offset_flat_indices(
                    self.fluid_flat, -k * step, spatial_shape, periodic=periodic
                )
                if not periodic and not bool(inside.all()):
                    raise RuntimeError(
                        "a node behind a link left the (padded) brick; increase "
                        "halo_width on sharded axes to at least the lattice stencil "
                        "reach times the interpolation degree."
                    )
                chain.append(node)
            fluid = [
                torch.ones_like(self.fluid_flat, dtype=torch.bool)
                if solid is None
                else ~solid[node]
                for node in chain
            ]
            self.built[key] = LinkReach(
                sent=torch.stack(
                    [self.direction * cells + node for node in chain[:-1]], dim=1
                ),
                returned=torch.stack(
                    [self.opposite * cells + node for node in chain[1:]], dim=1
                ),
                valid_sent=torch.stack(fluid, dim=1),
                valid_returned=torch.stack([fluid[0], *fluid[:-1]], dim=1),
            )
        return self.built[key]


def extract_fluid_solid_links(
    solid_mask: torch.Tensor,
    units: torch.Tensor,
    *,
    opposite: torch.Tensor | None = None,
    periodic: bool = True,
    domain_decomposition: DomainDecomposition | None = None,
) -> BoundaryLinkSet:
    """
    Build fluid→solid links from a volumetric solid mask and integer link vectors.

    Under domain decomposition with halos, the function first exchanges the halo of the
    solid mask. Fluid cells on this rank then see the solids that neighbours own. The
    stored flats stay in **local-core** coordinates. Solid flats can refer to ghost
    cells.

    Args:
        solid_mask: Boolean mask of the solid cells, shape ``(*grid)``.
        units: Integer link vectors of the lattice, shape ``(Q, D)``.
        opposite: The opposite channel of each channel. ``None`` finds it from
            ``units``.
        periodic: Whether the grid wraps. Ignored under domain decomposition with halos.
        domain_decomposition: The layout. ``None`` for an undecomposed grid.

    Returns:
        The link set.
    """
    dd = domain_decomposition
    if dd is not None and dd.enabled and any(h > 0 for h in dd.halo_widths):
        return _extract_fluid_solid_links_dd(
            solid_mask, units, domain_decomposition=dd, opposite=opposite
        )
    return _extract_fluid_solid_links_local(
        solid_mask, units, opposite=opposite, periodic=periodic
    )


def _extract_fluid_solid_links_local(
    solid_mask: torch.Tensor,
    units: torch.Tensor,
    *,
    opposite: torch.Tensor | None = None,
    periodic: bool = True,
) -> BoundaryLinkSet:
    """In-brick link extract (``torch.roll`` when ``periodic``)."""
    if solid_mask.dtype != torch.bool:
        solid_mask = solid_mask.to(dtype=torch.bool)
    device = solid_mask.device
    spatial_shape = tuple(solid_mask.shape)
    n_spatial = len(spatial_shape)
    if units.shape[-1] != n_spatial:
        raise ValueError(
            f"units trailing dim {units.shape[-1]} != mask dims {n_spatial}"
        )

    opp = (
        opposite
        if opposite is not None
        else opposite_direction_indices(units.to(device=device))
    )
    fluid = ~solid_mask
    q = units.shape[0]

    dir_chunks: list[torch.Tensor] = []
    opp_chunks: list[torch.Tensor] = []
    fluid_chunks: list[torch.Tensor] = []
    solid_chunks: list[torch.Tensor] = []
    normal_chunks: list[torch.Tensor] = []
    involved = torch.zeros_like(fluid)

    flat_index = torch.arange(solid_mask.numel(), device=device).reshape(spatial_shape)

    for qi in range(q):
        e = [int(v) for v in units[qi].tolist()]
        if all(v == 0 for v in e):
            continue
        if periodic:
            neigh_solid = solid_mask
            for dim, shift in enumerate(e):
                if shift != 0:
                    neigh_solid = torch.roll(neigh_solid, shifts=-shift, dims=dim)
            link = fluid & neigh_solid
            if not bool(link.any()):
                continue
            solid_idx = flat_index
            for dim, shift in enumerate(e):
                if shift != 0:
                    solid_idx = torch.roll(solid_idx, shifts=-shift, dims=dim)
            solid_at_link = solid_idx[link]
            link_flat = flat_index[link]
        else:
            fluid_flat_all = flat_index[fluid]
            if fluid_flat_all.numel() == 0:
                continue
            solid_cand, valid = offset_flat_indices(
                fluid_flat_all, e, spatial_shape, periodic=False
            )
            if not bool(valid.any()):
                continue
            solid_vals = solid_mask.reshape(-1)[solid_cand]
            keep = valid & solid_vals
            if not bool(keep.any()):
                continue
            link_flat = fluid_flat_all[keep]
            solid_at_link = solid_cand[keep]
            link = torch.zeros_like(fluid)
            link.view(-1)[link_flat] = True

        involved = involved | link
        n = int(link.sum().item()) if periodic else solid_at_link.numel()
        dir_chunks.append(torch.full((n,), qi, dtype=torch.long, device=device))
        opp_chunks.append(
            torch.full((n,), int(opp[qi].item()), dtype=torch.long, device=device)
        )
        if periodic:
            fluid_chunks.append(flat_index[link])
            solid_chunks.append(solid_at_link)
        else:
            fluid_chunks.append(link_flat)
            solid_chunks.append(solid_at_link)
        normal = torch.tensor(e, dtype=torch.float32, device=device)
        normal_chunks.append(normal.unsqueeze(0).expand(n, -1).clone())

    if not dir_chunks:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return BoundaryLinkSet(
            fluid_mask=involved,
            direction=empty,
            opposite=empty,
            fluid_flat=empty,
            solid_flat=empty,
            link_fraction=None,
            normal=None,
            solid_flat_mask=solid_mask.reshape(-1),
        )

    return BoundaryLinkSet(
        fluid_mask=involved,
        direction=torch.cat(dir_chunks),
        opposite=torch.cat(opp_chunks),
        fluid_flat=torch.cat(fluid_chunks),
        solid_flat=torch.cat(solid_chunks),
        link_fraction=None,
        normal=torch.cat(normal_chunks, dim=0),
        solid_flat_mask=solid_mask.reshape(-1),
    )


def core_links_from_halo_padded_solid(
    padded_solid: torch.Tensor,
    *,
    local_shape: tuple[int, ...],
    halo_origin: tuple[int, ...] | list[int],
    units: torch.Tensor,
    opposite: torch.Tensor | None = None,
) -> BoundaryLinkSet:
    """
    Discover the links on a halo-padded solid mask and keep core-relative flats.

    Args:
        padded_solid: Boolean mask of the solid cells of the padded brick.
        local_shape: Number of cells along each spatial axis of the core.
        halo_origin: Index of the first core cell along each axis of the padded brick.
        units: Integer link vectors of the lattice, shape ``(Q, D)``.
        opposite: The opposite channel of each channel. ``None`` finds it from
            ``units``.

    Returns:
        The link set of the core, with core-relative flats.

    Raises:
        ValueError: If the dimensions of ``local_shape``, ``padded_solid`` and
            ``halo_origin`` differ.
    """
    if padded_solid.dtype != torch.bool:
        padded_solid = padded_solid.to(dtype=torch.bool)
    device = padded_solid.device
    padded_shape = tuple(padded_solid.shape)
    local_shape = tuple(local_shape)
    origin = list(halo_origin)
    if len(origin) != len(local_shape) or len(padded_shape) != len(local_shape):
        raise ValueError(
            f"shape mismatch: local={local_shape}, padded={padded_shape}, "
            f"origin={origin}"
        )

    links_pad = _extract_fluid_solid_links_local(
        padded_solid, units, opposite=opposite, periodic=False
    )
    if links_pad.is_empty():
        empty = torch.empty(0, dtype=torch.long, device=device)
        return BoundaryLinkSet(
            fluid_mask=torch.zeros(local_shape, dtype=torch.bool, device=device),
            direction=empty,
            opposite=empty,
            fluid_flat=empty,
            solid_flat=empty,
            link_fraction=None,
            normal=None,
        )

    coords = list(torch.unravel_index(links_pad.fluid_flat, padded_shape))
    in_core = torch.ones(links_pad.n_links, dtype=torch.bool, device=device)
    for d in range(len(local_shape)):
        in_core = (
            in_core
            & (coords[d] >= origin[d])
            & (coords[d] < origin[d] + local_shape[d])
        )
    if not bool(in_core.any()):
        empty = torch.empty(0, dtype=torch.long, device=device)
        return BoundaryLinkSet(
            fluid_mask=torch.zeros(local_shape, dtype=torch.bool, device=device),
            direction=empty,
            opposite=empty,
            fluid_flat=empty,
            solid_flat=empty,
            link_fraction=None,
            normal=None,
        )

    def _to_core(flat: torch.Tensor) -> torch.Tensor:
        c = list(torch.unravel_index(flat, padded_shape))
        for d in range(len(local_shape)):
            c[d] = c[d] - origin[d]
        out = c[0]
        for d in range(1, len(local_shape)):
            out = out * local_shape[d] + c[d]
        return out

    fluid_core = _to_core(links_pad.fluid_flat[in_core])
    solid_core = _to_core(links_pad.solid_flat[in_core])
    involved = torch.zeros(local_shape, dtype=torch.bool, device=device)
    involved.view(-1)[fluid_core] = True
    normal = None if links_pad.normal is None else links_pad.normal[in_core]
    return BoundaryLinkSet(
        fluid_mask=involved,
        direction=links_pad.direction[in_core],
        opposite=links_pad.opposite[in_core],
        fluid_flat=fluid_core,
        solid_flat=solid_core,
        link_fraction=None,
        normal=normal,
    )


def _extract_fluid_solid_links_dd(
    solid_mask: torch.Tensor,
    units: torch.Tensor,
    *,
    domain_decomposition: DomainDecomposition,
    opposite: torch.Tensor | None = None,
) -> BoundaryLinkSet:
    from neurde.runtime.distributed.halo import exchange_halo

    local_shape = tuple(solid_mask.shape)
    padded = exchange_halo(solid_mask, domain_decomposition)
    halo_widths = list(domain_decomposition.halo_widths)
    sharded = {
        ax
        for ax in domain_decomposition.sharded_axes
        if ax < len(halo_widths) and halo_widths[ax] > 0
    }
    origin = [halo_widths[d] if d in sharded else 0 for d in range(len(local_shape))]
    return core_links_from_halo_padded_solid(
        padded,
        local_shape=local_shape,
        halo_origin=origin,
        units=units,
        opposite=opposite,
    )


def offset_flat_indices(
    flat: torch.Tensor,
    offset: torch.Tensor | list[int] | tuple[int, ...],
    spatial_shape: tuple[int, ...],
    *,
    periodic: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Offset raveled indices, and optionally refuse the periodic wrap.

    When ``periodic`` is true, the result matches ``torch.roll`` wrap and ``valid`` is
    all true.

    Args:
        flat: Raveled indices into ``spatial_shape``.
        offset: One offset for every index, shape ``(D,)``, or one for each index, shape
            ``(n, D)``.
        spatial_shape: Number of cells along each spatial axis.
        periodic: Whether to wrap. If false, an offset that leaves the grid is clamped
            and marked invalid.

    Returns:
        The raveled indices after the offset, and a boolean mask that marks the valid
        ones.

    Raises:
        ValueError: If ``offset`` has the wrong length or shape, or more than 2
            dimensions.
    """
    if flat.numel() == 0:
        empty = flat
        return empty, torch.empty(0, dtype=torch.bool, device=flat.device)
    off = torch.as_tensor(offset, device=flat.device, dtype=torch.long)
    n_dim = len(spatial_shape)
    coords = list(torch.unravel_index(flat, spatial_shape))
    valid = torch.ones(flat.shape[0], dtype=torch.bool, device=flat.device)
    if off.ndim == 1:
        if off.numel() != n_dim:
            raise ValueError(f"offset length {off.numel()} != spatial dims {n_dim}")
        for d in range(n_dim):
            size = spatial_shape[d]
            raw = coords[d] + int(off[d].item())
            if periodic:
                coords[d] = raw % size
            else:
                valid = valid & (raw >= 0) & (raw < size)
                coords[d] = raw.clamp(0, size - 1)
    elif off.ndim == 2:
        if off.shape != (flat.numel(), n_dim):
            raise ValueError(
                f"offset shape {tuple(off.shape)} != ({flat.numel()}, {n_dim})"
            )
        for d in range(n_dim):
            size = spatial_shape[d]
            raw = coords[d] + off[:, d]
            if periodic:
                coords[d] = raw % size
            else:
                valid = valid & (raw >= 0) & (raw < size)
                coords[d] = raw.clamp(0, size - 1)
    else:
        raise ValueError(f"offset must be 1D or 2D; got ndim={off.ndim}")
    out = coords[0]
    for d in range(1, n_dim):
        out = out * spatial_shape[d] + coords[d]
    return out, valid


def shift_link_flats_for_halo(
    links: BoundaryLinkSet,
    *,
    local_shape: tuple[int, ...],
    domain_decomposition: DomainDecomposition,
) -> tuple[BoundaryLinkSet, tuple[int, ...]]:
    """
    Re-index link flats from local-core coordinates into a halo-padded brick.

    Solid flats can lie outside the core when the neighbour lives in a ghost.

    Args:
        links: The link set, with local-core flats.
        local_shape: Number of cells along each spatial axis of the core.
        domain_decomposition: The layout. A disabled layout, or one with no halo on a
            sharded axis, leaves the links unchanged.

    Returns:
        The link set in padded coordinates, and the padded shape.
    """
    if links.is_empty() or not domain_decomposition.enabled:
        return links, local_shape

    halo_widths = list(domain_decomposition.halo_widths)
    sharded = {
        ax
        for ax in domain_decomposition.sharded_axes
        if ax < len(halo_widths) and halo_widths[ax] > 0
    }
    if not sharded:
        return links, local_shape

    n_dim = len(local_shape)
    padded_shape = tuple(
        local_shape[d] + (2 * halo_widths[d] if d in sharded else 0)
        for d in range(n_dim)
    )
    origin = [halo_widths[d] if d in sharded else 0 for d in range(n_dim)]

    def _unravel_core_relative(flat: torch.Tensor) -> list[torch.Tensor]:
        coords: list[torch.Tensor] = []
        rem = flat.to(dtype=torch.long)
        for d in range(n_dim - 1, 0, -1):
            size = local_shape[d]
            q = torch.div(rem, size, rounding_mode="floor")
            coords.insert(0, rem - q * size)
            rem = q
        coords.insert(0, rem)
        return coords

    def _shift(flat: torch.Tensor) -> torch.Tensor:
        coords = _unravel_core_relative(flat)
        for d in range(n_dim):
            coords[d] = coords[d] + origin[d]
        out = coords[0]
        for d in range(1, n_dim):
            out = out * padded_shape[d] + coords[d]
        return out

    return (
        BoundaryLinkSet(
            fluid_mask=links.fluid_mask,
            direction=links.direction,
            opposite=links.opposite,
            fluid_flat=_shift(links.fluid_flat),
            solid_flat=_shift(links.solid_flat),
            link_fraction=links.link_fraction,
            normal=links.normal,
        ),
        padded_shape,
    )


@dataclass(frozen=True)
class ThinWallLinks:
    """
    The links that cross a zero-thickness wall, for the thin-wall bounce-back.

    `thin_wall_links` builds them for a 2D grid only. A wall is a line there, with one
    other axis to run along.

    Args:
        mask_below: Boolean mask of the cell layer below the wall.
        mask_above: Boolean mask of the cell layer above the wall.
        vel_positive: The channels whose link along the axis of the wall is positive.
        opposite: The reverse channel of each channel.
    """

    mask_below: torch.Tensor
    mask_above: torch.Tensor
    vel_positive: torch.Tensor
    opposite: torch.Tensor

    @cached_property
    def crossings(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        The crossing positions of the thin wall, as ``(source, target)``.

        The positions index ``dist.reshape(B, Q * cells)``. The source is what crosses
        the wall, and the target is where it lands. A positive channel's population in
        the layer above becomes its opposite's there. A negative channel's population
        below becomes its opposite's there. Each link is reflected, and no position is
        read after it is written.
        """
        cells = self.mask_above.numel()
        above = self.mask_above.flatten().nonzero().flatten()
        below = self.mask_below.flatten().nonzero().flatten()
        positive = self.vel_positive[:, None] * cells
        negative = self.opposite[self.vel_positive][:, None] * cells
        source = torch.cat([(positive + above).flatten(), (negative + below).flatten()])
        target = torch.cat([(negative + above).flatten(), (positive + below).flatten()])
        return source, target

    def reflect(self, dist: torch.Tensor) -> torch.Tensor:
        """
        Bounce back every population that crossed the wall.

        Args:
            dist: Populations, shape ``(B, Q, *grid)``.

        Returns:
            A new tensor of the shape of ``dist``.
        """
        source, target = self.crossings
        flat = dist.reshape(dist.shape[0], -1).clone()
        flat[:, target] = dist.reshape(dist.shape[0], -1)[:, source]
        return flat.view_as(dist)


def thin_wall_links(
    *,
    axis: int,
    position: int,
    start: int,
    end: int,
    spatial_grid: Sequence[int],
    units: torch.Tensor,
    opposite: torch.Tensor,
    device: torch.device,
) -> ThinWallLinks:
    """
    Build the links across a wall between ``position - 1`` and ``position``.

    The wall is a line on a 2D grid. A 3D wall is a plane with two other axes, and the
    function refuses it.

    Args:
        axis: The axis normal to the wall, 0 or 1.
        position: Index of the first cell layer above the wall.
        start: First cell of the wall along the other axis.
        end: End of the wall along the other axis, exclusive.
        spatial_grid: Number of cells along each spatial axis.
        units: Integer link vectors of the lattice, shape ``(Q, D)``.
        opposite: The opposite channel of each channel.
        device: Device of the masks.

    Returns:
        The links that cross the wall.

    Raises:
        ValueError: If the grid is not 2D, or *axis* is not 0 or 1.
    """
    if len(spatial_grid) != 2:
        raise ValueError(
            f"a thin wall (link_bounce_back) needs a 2D grid, got {tuple(spatial_grid)}"
        )
    if axis not in (0, 1):
        raise ValueError(f"a thin wall's axis is 0 or 1, got {axis}")
    idxs = [torch.arange(s, device=device) for s in spatial_grid]
    grids = torch.meshgrid(idxs, indexing="ij")
    axis_grid = grids[axis]
    perp_axis = 1 - axis
    perp_grid = grids[perp_axis]
    in_extent = (perp_grid >= start) & (perp_grid < end)
    mask_below = (axis_grid == position - 1) & in_extent
    mask_above = (axis_grid == position) & in_extent
    axis_vel = units[:, axis]
    vel_positive = torch.where(axis_vel > 0)[0]
    return ThinWallLinks(mask_below, mask_above, vel_positive, opposite)
