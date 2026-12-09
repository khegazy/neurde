# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Mesoscopic Robin and Neumann reconstruction [@Li2026], for faces and walls.

The reconstruction is bounce-back plus a flux increment. It follows [@Li2026, Sec. 4.2].

:class:`~neurde.solver.lbm.boundaries.domain.robin.Robin` uses it on domain faces. The
obstacle walls
:class:`~neurde.solver.lbm.boundaries.walls.conditions.thermal.AdiabaticWall` and
:class:`~neurde.solver.lbm.boundaries.walls.conditions.thermal.RobinWall` use it on
links. Faces and walls share these functions, so the file sits beside both folders.
Continuum LODI/CBC and Grad Hermite walls stay elsewhere.

References:
    - [@Li2026]: the Robin and Neumann reconstruction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from neurde.runtime.distributed.layout import DomainDecomposition
    from neurde.solver.lbm.boundaries.walls.links import BoundaryLinkSet


def robin_m_scheme_unknowns(
    F_face: torch.Tensor,
    *,
    collided_face: torch.Tensor,
    collided_interior: torch.Tensor,
    face_distance: float,
    unknown: torch.Tensor,
    opposite: torch.Tensor,
    flux_share: torch.Tensor,
    delta_flux: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    """
    Return ``F_face`` with its unknown channels set by the M-scheme of a Robin face.

    The scheme is [@Li2026, Sec. 4.2.2, Eqs. 25-29]. It covers Robin and Neumann faces. Let
    ``α' = opposite[α]``. Let ``h_rel`` be the **post-collision** populations at the
    face node ``A`` and at the interior node ``E``, before they stream. The scheme
    imposes the flux at the mid-link point ``M`` (``MX = ½ Δx``). The value at ``A``
    follows from that flux and from the population that streamed to ``E``::

        h_rel,α'(M) = (½ - d) h_rel,α'(E) + (½ + d) h_rel,α'(A)
        h_α(A)      = [(d - ½) h_rel,α(A) + h_rel,α'(M) + Δh_flux,α] / (d + ½)

    For ``d = ½`` the scheme is bounce-back of the outgoing population of the face node
    plus the increment.

    The arguments ``collided_face`` and ``collided_interior`` are post-collision arrays.
    A face runs after the stream. The outgoing population of the face node in ``F_face``
    is then what arrived from ``E``. Reading it for ``h_rel,α'(A)`` puts the surface
    half a cell too deep and breaks conservation
    (``docs/lattice-boltzmann/obstacle-walls.qmd``, "Robin face").

    The flux ``F`` in lattice units (a temperature times cells per step) is the flux
    through one face node per step. ``flux_share`` (:func:`flux_shares`, one entry per
    unknown channel) splits it over the channels so that they add up to it. The known channels are those of
    ``F_face``, unchanged. The delivered flux is ``F`` at every ``d`` (steady diffusion
    into a strip). For ``d < ½`` and ``τ`` close to ½, the closure amplifies a
    grid-scale mode along the face
    (``docs/notes/plans/thermal_robin_face_and_link_walls.md``).

    Args:
        F_face: Populations at the face plane, shape ``(B, Q, ...)``.
        collided_face: Post-collision populations at the face node, same shape as
            ``F_face``.
        collided_interior: Post-collision populations at the interior node, same shape.
        face_distance: The distance ``d`` in the formulas, in ``(0, 1]``.
        unknown: The indices of the unknown channels.
        opposite: The opposite channel of each channel.
        flux_share: The share of the flux increment of each unknown channel, one entry
            for each unknown channel.
        delta_flux: The flux increment ``Δh_flux``. Zero gives a Neumann face.

    Returns:
        A new tensor of the shape of ``F_face``, with the unknown channels replaced.

    Raises:
        ValueError: If ``face_distance`` is not in ``(0, 1]``.
    """
    d = face_distance
    if not (0.0 < d <= 1.0):
        raise ValueError(f"face_distance must be in (0, 1]; got {face_distance!r}")
    out = F_face.clone()
    unk = unknown.to(device=F_face.device, dtype=torch.long)
    opp = opposite.to(device=F_face.device, dtype=torch.long)[unk]
    share = flux_share.to(F_face).view(1, -1, *([1] * (F_face.ndim - 2)))
    h_M = (
        (0.5 - d) * collided_interior[:, opp]
        + (0.5 + d) * collided_face[:, opp]
        + delta_flux * share
    )
    out[:, unk] = ((d - 0.5) * collided_face[:, unk] + h_M) / (d + 0.5)
    return out


def flux_shares(weights: torch.Tensor, unknown: torch.Tensor) -> torch.Tensor:
    """
    Return the share of a face node's flux increment that each unknown channel carries.

    The increment ``Δh_flux = F Δt / Δx`` of [@Li2026, Eq. 23] is for one bounce-back event
    per face node (D3Q7, D2Q5). D2Q9 has three unknown channels at a flat face. Adding
    the full increment to each of them delivers ``3 F``. The function splits the
    increment in proportion to the lattice weights of the unknown channels,
    ``w_α / Σ w`` (``6 w_α`` for D2Q9). The channels then add up to the increment.

    Args:
        weights: The lattice weights, shape ``(Q,)``.
        unknown: The indices of the unknown channels.

    Returns:
        The shares, one for each unknown channel. They sum to 1.
    """
    w = weights[unknown]
    return w / w.sum()


def link_flux_shares(links: BoundaryLinkSet, weights: torch.Tensor) -> torch.Tensor:
    """
    Return the share of the flux increment of each wall link, shape ``(n_links,)``.

    A fluid node next to a wall has the increment of one face element to deliver
    (:func:`flux_shares`). Its links split the increment in proportion to the weights of
    their incoming channels. A node on a flat axis-aligned wall (three links on D2Q9)
    gets ``6 w_α`` per link. A node at a corner with two links gets the same total. A
    curved wall delivers ``F`` per exposed fluid node. That is the face element that the
    physics of [@Li2026] assumes, and it is not the true area of the surface.

    Args:
        links: The fluid-solid links of the wall.
        weights: The lattice weights, shape ``(Q,)``.

    Returns:
        The share of each link.
    """
    w = weights[links.opposite]
    if links.is_empty():
        return w
    total = torch.zeros(int(links.fluid_flat.max()) + 1, dtype=w.dtype, device=w.device)
    total.index_add_(0, links.fluid_flat, w)
    return w / total[links.fluid_flat]


def write_links(
    dist: torch.Tensor, positions: torch.Tensor, values: torch.Tensor
) -> torch.Tensor:
    """
    Write values at link positions of a population field, out of place.

    The result is ``dist`` with ``dist.reshape(B, Q * cells)[:, positions] = values``.

    Args:
        dist: Populations, shape ``(B, Q, *grid)``.
        positions: Positions in ``dist.reshape(B, Q * cells)``.
        values: The values to write at ``positions``.

    Returns:
        A new tensor of the shape of ``dist``.
    """
    flat = dist.reshape(dist.shape[0], -1).clone()
    flat[:, positions] = values
    return flat.view_as(dist)


def add_link_flux_increment(
    dist: torch.Tensor,
    links: BoundaryLinkSet,
    delta_flux: torch.Tensor | float,
) -> torch.Tensor:
    """
    Add ``Δh_flux`` to the incoming (bounced) channel at each fluid link node.

    Call it after bounce-back. ``links`` is a
    :class:`~neurde.solver.lbm.boundaries.walls.links.BoundaryLinkSet` or a duck-typed
    equivalent. A zero increment is a no-op.

    Args:
        dist: Populations after bounce-back, shape ``(B, Q, *grid)``.
        links: The fluid-solid links of the wall.
        delta_flux: A scalar or a tensor of length ``n_links``, in lattice population
            units ([@Li2026, Eq. 23]).

    Returns:
        ``dist`` with the increment added, or ``dist`` itself when the increment is
        zero.

    Raises:
        ValueError: If ``delta_flux`` has a length other than 1 and other than
            ``n_links``.
    """
    if links.is_empty():
        return dist
    if isinstance(delta_flux, (int, float)):
        if delta_flux == 0.0:
            return dist
        delta = torch.full(
            (links.n_links,),
            delta_flux,
            device=dist.device,
            dtype=dist.dtype,
        )
    else:
        delta = delta_flux.to(device=dist.device, dtype=dist.dtype)
        if delta.numel() == 1:
            if float(delta.reshape(()).item()) == 0.0:
                return dist
            delta = delta.reshape(()).expand(links.n_links)
        elif delta.shape[0] != links.n_links:
            raise ValueError(
                f"delta_flux length {delta.shape[0]} != n_links {links.n_links}"
            )
        if bool(torch.all(delta == 0)):
            return dist

    at = links.offsets(tuple(dist.shape[2:]))
    flat = dist.reshape(dist.shape[0], -1)
    return write_links(dist, at.incoming, flat[:, at.incoming] + delta)


def robin_m_scheme_link_post_stream(
    dist: torch.Tensor,
    links: BoundaryLinkSet,
    *,
    lattice_units: torch.Tensor,
    delta_flux: torch.Tensor | float = 0.0,
    domain_decomposition: DomainDecomposition | None = None,
) -> torch.Tensor:
    """
    Apply the M-scheme bounce-back with flux to Bouzidi obstacle links.

    This is [@Li2026, Sec. 4.2.2, Eqs. 25-29]. ``q = 1/2`` recovers halfway bounce-back plus ``Δh_flux``.

    Args:
        dist: Populations after the stream, shape ``(B, Q, *grid)``.
        links: The fluid-solid links, with ``link_fraction`` set.
        lattice_units: Integer link vectors of the lattice, shape ``(Q, D)``.
        delta_flux: A scalar or a tensor of length ``n_links`` ([@Li2026, Eq. 23]).
        domain_decomposition: The layout. When it is enabled, the function exchanges
            halos and works on the padded brick.

    Returns:
        A new tensor of the shape of ``dist``.

    Raises:
        ValueError: If ``links.link_fraction`` is ``None`` or ``delta_flux`` has a
            length other than 1 and other than ``n_links``.
    """
    from neurde.runtime.distributed.halo import exchange_halo, strip_halo
    from neurde.solver.lbm.boundaries.walls.bouzidi import (
        validate_bouzidi_halo_widths,
    )
    from neurde.solver.lbm.boundaries.walls.links import (
        shift_link_flats_for_halo,
    )

    if links.is_empty():
        return dist
    if links.link_fraction is None:
        raise ValueError(
            "robin M-scheme requires links.link_fraction; "
            "use BouzidiContext.assign_fractions or refresh_bouzidi_fractions"
        )

    if isinstance(delta_flux, (int, float)):
        delta = torch.full(
            (links.n_links,),
            delta_flux,
            device=dist.device,
            dtype=dist.dtype,
        )
    else:
        delta = delta_flux.to(device=dist.device, dtype=dist.dtype)
        if delta.numel() == 1:
            delta = delta.reshape(()).expand(links.n_links)
        elif delta.shape[0] != links.n_links:
            raise ValueError(
                f"delta_flux length {delta.shape[0]} != n_links {links.n_links}"
            )

    dd = domain_decomposition
    work = dist
    work_links = links
    work_delta = delta
    if dd is not None and dd.enabled:
        units_abs = lattice_units.to(dtype=torch.long).abs()
        min_halo = max(1, int(units_abs.max().item()) if units_abs.numel() else 1)
        validate_bouzidi_halo_widths(dd, min_halo=min_halo)
        local_shape = tuple(dist.shape[2:])
        work = exchange_halo(dist, dd)
        work_links, _padded = shift_link_flats_for_halo(
            links, local_shape=local_shape, domain_decomposition=dd
        )

    spatial_shape = tuple(work.shape[2:])
    at = work_links.offsets(spatial_shape)
    behind = work_links.reach(
        lattice_units.to(device=work.device),
        spatial_shape,
        periodic=not (dd is not None and dd.enabled),
        depth=1,
    ).returned[:, 0]
    flat = work.reshape(work.shape[0], -1)
    q = work_links.require_link_fraction().to(dtype=work.dtype)
    h_M = (0.5 - q) * flat[:, at.fluid] + (0.5 + q) * flat[:, at.solid] + work_delta
    value = ((q - 0.5) * flat[:, behind] + h_M) / (q + 0.5)
    out = write_links(work, at.incoming, value)

    if dd is not None and dd.enabled:
        return strip_halo(out, dd)
    return out
