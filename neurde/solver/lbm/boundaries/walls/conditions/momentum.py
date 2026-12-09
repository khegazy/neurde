# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
``StationaryNoSlip``: the no-slip momentum condition on fluid-solid LBM links.

The wall manager builds one for each solid wall with a link condition. It applies it to
the mass population, and to the energy population when the wall has no thermal policy.
The thermal walls act on the energy population alone, so they have their own file.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import torch

from neurde.io.rollout.geometry_metadata import BoundaryDisplayStyle
from neurde.lattice.lattice import Lattice
from neurde.solver.lbm.boundaries.mesoscopic_reconstruction import write_links
from neurde.solver.lbm.boundaries.walls.bouzidi import BouzidiContext
from neurde.solver.lbm.boundaries.walls.links import BoundaryLinkSet
from neurde.solver.lbm.boundaries.walls.post_stream import (
    halfway_bounce_back_post_stream,
)

if TYPE_CHECKING:
    from neurde.runtime.distributed.layout import DomainDecomposition


@dataclass
class StationaryNoSlip:
    """
    Stationary no-slip wall by bounce-back, with an optional Ladd term.

    The bounce-back geometry is halfway or Bouzidi. The Ladd term is the Ladd
    moving-wall correction.

    Args:
        links: The fluid-solid links of the wall.
        device: The run's device.
        dtype: The run's precision.
        apply_ladd_correction: Whether to add Ladd's correction after the bounce-back.
        wall_geometry: ``"halfway"`` or ``"bouzidi"``.
        bouzidi: The Bouzidi context. Required when ``wall_geometry`` is ``"bouzidi"``.
        lattice: The velocity set. Required by the Ladd correction, which reads
            ``c_s^2``.
        domain_decomposition: The layout, passed to halfway bounce-back.
        wall_velocity: How fast the wall moves, shape ``(D,)``, in cells per step.
            ``None`` means at rest. Only the Ladd correction reads it.
    """

    DISPLAY: ClassVar[BoundaryDisplayStyle] = BoundaryDisplayStyle(
        key="stationary_noslip",
        label="no-slip",
        color="#4C78A8",
        hatch=None,
        fill_interior=False,
    )

    links: BoundaryLinkSet
    device: torch.device
    dtype: torch.dtype
    apply_ladd_correction: bool = False
    wall_geometry: str = "halfway"
    bouzidi: BouzidiContext | None = None
    lattice: Lattice | None = None
    domain_decomposition: DomainDecomposition | None = None
    wall_velocity: torch.Tensor | None = None

    def _ladd_moving_wall_correction(
        self,
        dist: torch.Tensor,
        *,
        density: torch.Tensor,
        wall_velocity: torch.Tensor,
        lattice_velocities: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply the Ladd momentum correction to already bounced-back incoming populations.

        The correction is

            ``f_bar(x_f) <- f_bar(x_f) - 2 w_q rho (c_q · u_w) / c_s^2``

        at the fluid nodes, for each fluid→solid outgoing direction ``q``. Consider a
        lab-frame stationary wall on a *shifted* stencil. Pass the physical wall
        velocity (typically 0) while ``lattice_velocities`` include the shift. The
        correction then cancels the fictitious wall motion that a bare opposite-link
        bounce-back on the shifted set implies.

        Source: [@Ladd1994].

        Returns:
            The populations with the correction applied.

        Raises:
            ValueError: If ``lattice`` is not set.
        """
        links = self.links
        if links.is_empty():
            return dist
        if self.lattice is None:
            raise ValueError("Ladd correction requires lattice (c_s^2 = T_L)")
        bsz = dist.shape[0]
        rho_flat = density.reshape(bsz, -1)
        n_spatial = dist.ndim - 2
        if wall_velocity.ndim == 1:
            u_w = wall_velocity.view(1, -1, *([1] * n_spatial))
            u_w = u_w.expand(bsz, -1, *dist.shape[2:])
        else:
            u_w = wall_velocity
        u_flat = u_w.reshape(bsz, u_w.shape[1], -1)
        w = weights
        if w.ndim == 1:
            w = w.view(1, -1)
        cs2_t = torch.as_tensor(
            self.lattice.reference_temperature,
            device=self.device,
            dtype=self.dtype,
        )

        at = links.offsets(tuple(dist.shape[2:]))
        c_q = lattice_velocities[links.direction].to(dtype=self.dtype)
        rho = rho_flat[:, links.fluid_flat]
        c_dot_u = (c_q.T.unsqueeze(0) * u_flat[:, :, links.fluid_flat]).sum(dim=1)
        corr = 2.0 * w[:, links.direction] * rho * c_dot_u / cs2_t
        flat = dist.reshape(bsz, -1)
        return write_links(dist, at.incoming, flat[:, at.incoming] - corr)

    def apply(
        self,
        dist: torch.Tensor,
        *,
        density: torch.Tensor | None = None,
        lattice_velocities: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Bounce back the populations over the links, with Ladd's correction if on.

        Args:
            dist: Populations after the stream, shape ``(B, Q, *grid)``.
            density: Density, one value for each cell and batch entry. Required by the
                Ladd correction.
            lattice_velocities: Velocity of each channel, shape ``(Q, D)``. Required by
                the Ladd correction.
            weights: Lattice weights, shape ``(B, Q)`` or ``(1, Q)``. Required by the
                Ladd correction.

        Returns:
            The populations after bounce-back and the optional correction.

        Raises:
            ValueError: If the wall geometry is ``"bouzidi"`` and ``bouzidi`` is not
                set, if the wall geometry is neither ``"halfway"`` nor ``"bouzidi"``, or
                if the Ladd correction is on and ``density``, ``lattice_velocities`` or
                ``weights`` is missing.
        """
        if self.wall_geometry == "bouzidi":
            if self.bouzidi is None:
                raise ValueError(
                    "Bouzidi geometry requires bouzidi= BouzidiContext.from_solver(...)"
                )
            out = self.bouzidi.apply_post_stream(dist, self.links)
        elif self.wall_geometry == "halfway":
            out = halfway_bounce_back_post_stream(
                dist,
                self.links,
                domain_decomposition=self.domain_decomposition,
            )
        else:
            raise ValueError(
                f"unsupported wall geometry {self.wall_geometry!r}; "
                "use 'halfway' or 'bouzidi'"
            )
        if not self.apply_ladd_correction:
            return out
        if density is None or lattice_velocities is None or weights is None:
            raise ValueError(
                "Ladd correction requires density, lattice_velocities, and weights"
            )
        u_w = (
            self.wall_velocity
            if self.wall_velocity is not None
            else torch.zeros(
                lattice_velocities.shape[-1],
                device=self.device,
                dtype=self.dtype,
            )
        )
        return self._ladd_moving_wall_correction(
            out,
            density=density,
            wall_velocity=u_w,
            lattice_velocities=lattice_velocities,
            weights=weights,
        )
