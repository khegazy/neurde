# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The halfway bounce-back write of a fluid-solid link set, after a stream.

It returns the population that a fluid node sent into a solid neighbour to the fluid
node as its opposite channel. It exchanges halos under domain decomposition. The
momentum and the thermal wall conditions both call it, so it stays out of either.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from neurde.runtime.distributed.halo import exchange_halo, strip_halo
from neurde.solver.lbm.boundaries.mesoscopic_reconstruction import write_links
from neurde.solver.lbm.boundaries.walls.links import (
    BoundaryLinkSet,
    shift_link_flats_for_halo,
)

if TYPE_CHECKING:
    from neurde.runtime.distributed.layout import DomainDecomposition


def halfway_bounce_back_post_stream(
    dist: torch.Tensor,
    links: BoundaryLinkSet,
    *,
    domain_decomposition: DomainDecomposition | None = None,
) -> torch.Tensor:
    """
    Apply halfway bounce-back to the fluid-solid links after a full-domain stream.

    For each fluid→solid link along ``q`` into the solid neighbour ``x_s``, the function
    sets ``f[opposite[q]][x_f] = f[q][x_s]``.

    Under domain decomposition, the function halo-pads the populations. Solid neighbours
    on adjacent ranks are then readable (straddling solids).

    Source: [@Ladd1994; @Bouzidi2001].

    Args:
        dist: Populations after the stream, shape ``(B, Q, *grid)``.
        links: The fluid-solid links of the wall.
        domain_decomposition: The layout. When it is enabled, the function exchanges
            halos and works on the padded brick.

    Returns:
        A new tensor of the shape of ``dist``, or ``dist`` itself when ``links`` is
        empty.
    """
    if links.is_empty():
        return dist

    dd = domain_decomposition
    work = dist
    work_links = links
    if dd is not None and dd.enabled:
        local_shape = tuple(dist.shape[2:])
        work = exchange_halo(dist, dd)
        work_links, _padded = shift_link_flats_for_halo(
            links, local_shape=local_shape, domain_decomposition=dd
        )

    at = work_links.offsets(tuple(work.shape[2:]))
    out = write_links(work, at.incoming, work.reshape(work.shape[0], -1)[:, at.solid])

    if dd is not None and dd.enabled:
        return strip_halo(out, dd)
    return out


__all__ = ["halfway_bounce_back_post_stream"]
