# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
``MagneticWall``: the wall of the vector magnetic population on halfway links.

The wall manager builds one for each solid wall in a run that has a magnetic population.
It has its own file because that population has a component axis, shape
``(B, A, Q, *spatial)``. The scalar bounce-back of the momentum and thermal conditions
does not take that axis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from neurde.solver.lbm.boundaries.walls.links import BoundaryLinkSet


@dataclass
class MagneticWall:
    """
    The wall that a vector magnetic population ``g`` sees, on halfway links.

    The population has shape ``(B, A, Q, *spatial)``. Each component ``g_a`` obeys a
    scalar advection-diffusion equation. The wall is therefore the wall of a diffusing
    scalar [@Dellar2002]. The two walls are the two limits
    of the Shercliff wall condition [@Yahia2022].
    They are written as link-wise bounce-back and anti-bounce-back [@Li2026]:

    ``conducting``
        The normal gradient is zero, ``dB/dn = 0``. This is the limit of a wall of
        infinite conductance ratio. The population bounces back, ``g_qbar = g_q``. No
        flux crosses the wall, so the magnetic flux that the fluid holds is conserved.
    ``insulating``
        The field is the one outside the wall, ``B = B_wall``. No induced field exists
        when ``B_wall`` is the applied field. The population bounces back with its sign
        reversed and the wall's share added, ``g_qbar = -g_q + 2 w_q B_wall``. Flux
        leaves through the wall.

    Here ``g_q`` is what the fluid node sent into the solid, ``qbar`` is the link back,
    and ``w_q`` is the lattice weight. The wall sits halfway along the link.

    Args:
        links: The fluid-solid links of the wall.
        kind: The wall type, ``"conducting"`` or ``"insulating"``.
        weights: The lattice weights, shape ``(Q,)``.
        wall_field: The field ``B_wall`` at an insulating wall, shape ``(A,)``. A
            conducting wall does not read it.
    """

    links: BoundaryLinkSet
    kind: Literal["conducting", "insulating"]
    weights: torch.Tensor
    wall_field: torch.Tensor

    def apply(self, dist: torch.Tensor) -> torch.Tensor:
        """
        Bounce the magnetic population back over the links.

        Args:
            dist: The magnetic population after the stream, shape
                ``(B, A, Q, *spatial)``.

        Returns:
            A new tensor of the shape of ``dist``, with the incoming channel at each
            link node set.
        """
        if self.links.is_empty():
            return dist
        batch, components = dist.shape[:2]
        at = self.links.offsets(tuple(dist.shape[3:]))
        flat = dist.reshape(batch, components, -1)
        sent = flat[:, :, at.solid]
        if self.kind == "conducting":
            back = sent
        else:
            share = 2.0 * self.weights[self.links.direction] * self.wall_field[:, None]
            back = share.unsqueeze(0) - sent
        out = flat.clone()
        out[:, :, at.incoming] = back
        return out.reshape(dist.shape)
