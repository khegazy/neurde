# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Thermal wall conditions for the energy population ``G`` of two-population LBM.

The wall manager builds one of these for each solid wall with an energy population. They
share the post-stream link kernels of one base class. They have their own file because
they act on ``G`` and not on the mass population that the momentum condition owns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import torch

from neurde.io.rollout.geometry_metadata import BoundaryDisplayStyle
from neurde.solver.lbm.boundaries.mesoscopic_reconstruction import (
    add_link_flux_increment,
    robin_m_scheme_link_post_stream,
)
from neurde.solver.lbm.boundaries.walls.bouzidi import (
    bouzidi_link_post_stream,
)
from neurde.solver.lbm.boundaries.walls.links import BoundaryLinkSet
from neurde.solver.lbm.boundaries.walls.post_stream import (
    halfway_bounce_back_post_stream,
)

if TYPE_CHECKING:
    from neurde.runtime.distributed.layout import DomainDecomposition


class _ThermalGLinkPostStream:
    """Shared post-stream ``G`` link kernels that read the wall instance fields."""

    links: BoundaryLinkSet
    flux_share: torch.Tensor
    lattice_units: torch.Tensor | None
    domain_decomposition: DomainDecomposition | None

    def _wall_link_geometry(self) -> str:
        raise NotImplementedError

    def _bounce_back_g(self, g_dist: torch.Tensor) -> torch.Tensor:
        geometry = self._wall_link_geometry()
        if geometry == "bouzidi":
            if self.lattice_units is None:
                raise ValueError("Bouzidi thermal G requires lattice_units")
            return bouzidi_link_post_stream(
                g_dist,
                self.links,
                lattice_units=self.lattice_units,
                domain_decomposition=self.domain_decomposition,
            )
        if geometry == "halfway":
            return halfway_bounce_back_post_stream(
                g_dist,
                self.links,
                domain_decomposition=self.domain_decomposition,
            )
        raise ValueError(
            f"unsupported thermal geometry {geometry!r}; use 'halfway' or 'bouzidi'"
        )

    def _at_fluid_links(self, field: torch.Tensor) -> torch.Tensor:
        """
        Return the values of a field at the fluid link nodes.

        The field has shape ``(B, 1, *spatial)``. The method reads batch 0.

        Returns:
            The values, shape ``(n_links,)``.

        Raises:
            ValueError: If the field has fewer than three dimensions.
        """
        if field.ndim < 3:
            raise ValueError("field must be shaped (B, 1, *spatial)")
        flat = field.reshape(field.shape[0], field.shape[1], -1)
        return flat[0, 0, self.links.fluid_flat]

    def _robin_g(
        self,
        g_dist: torch.Tensor,
        delta_flux: torch.Tensor | float,
        energy_per_temperature_flux: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply the bounce-back plus flux, with M-scheme placement for Bouzidi.

        The scheme is that of [@Li2026, Sec. 4.2.2]. *delta_flux* is the flux of temperature through the face element of one fluid
        node. ``energy_per_temperature_flux`` (a ``(B, 1, *spatial)`` field from
        :meth:`~neurde.physics_schemes.compressible_fluids.physics.CompressibleFluids.energy_population_per_temperature_flux`)
        turns it into what ``G`` holds. Each link carries its ``flux_share`` of that
        (:func:`link_flux_shares`).

        Returns:
            The populations with the flux applied.

        Raises:
            ValueError: If the geometry is neither ``"halfway"`` nor ``"bouzidi"``, or
                is ``"bouzidi"`` and ``lattice_units`` is not set.
        """
        if self.links.is_empty():
            return g_dist
        delta_flux = (
            delta_flux
            * self._at_fluid_links(energy_per_temperature_flux)
            * self.flux_share
        )
        geometry = self._wall_link_geometry()
        if geometry == "halfway":
            out = self._bounce_back_g(g_dist)
            return add_link_flux_increment(out, self.links, delta_flux)
        if geometry == "bouzidi":
            if self.lattice_units is None:
                raise ValueError("Bouzidi Robin / adiabatic G requires lattice_units")
            return robin_m_scheme_link_post_stream(
                g_dist,
                self.links,
                lattice_units=self.lattice_units,
                delta_flux=delta_flux,
                domain_decomposition=self.domain_decomposition,
            )
        raise ValueError(
            f"unsupported thermal geometry {geometry!r}; use 'halfway' or 'bouzidi'"
        )


@dataclass
class IsothermalWall(_ThermalGLinkPostStream):
    """
    Isothermal wall on halfway links, for the energy population ``G``: pure bounce-back.

    Bounce-back does not impose the wall temperature ``T_w`` through the populations.
    A fixed-equilibrium interior (``interior: fixed_equilibrium``) holds the
    temperature of the cells behind the wall.

    Args:
        links: The fluid-solid links of the wall.
        wall_geometry: ``"halfway"`` or ``"bouzidi"``.
        lattice_units: Integer link vectors, shape ``(Q, D)``. Required for
            ``"bouzidi"``.
        domain_decomposition: The layout, passed to the bounce-back.
    """

    DISPLAY: ClassVar[BoundaryDisplayStyle] = BoundaryDisplayStyle(
        key="isothermal",
        label="isothermal",
        color="#F58518",
        hatch="//",
        fill_interior=False,
    )

    links: BoundaryLinkSet
    wall_geometry: str = "halfway"
    lattice_units: torch.Tensor | None = None
    domain_decomposition: DomainDecomposition | None = None

    def _wall_link_geometry(self) -> str:
        return self.wall_geometry

    def apply(self, g_dist: torch.Tensor) -> torch.Tensor:
        """
        Bounce the energy population back over the links.

        Args:
            g_dist: The energy population after the stream, shape ``(B, Q, *grid)``.

        Returns:
            The population after bounce-back.
        """
        if self.links.is_empty():
            return g_dist
        return self._bounce_back_g(g_dist)


@dataclass
class AdiabaticWall(_ThermalGLinkPostStream):
    """
    Zero normal heat-flux (Neumann, adiabatic) wall for the energy population ``G``.

    The wall is the bounce-back plus a flux increment with ``F = 0``
    [@Li2026, Sec. 4.2.2]. A nonzero constant ``wall_flux`` (a flux of temperature, into
    the fluid) is allowed for simple Robin tests. Prefer :class:`RobinWall` for
    ``F = k_r (T_eq - T)``. Bouzidi geometry uses the M-scheme [@Li2026], so the flux is
    placed at mid-link for ``q ≠ 1/2``.

    Args:
        links: The fluid-solid links of the wall.
        flux_share: The share of the flux increment that each link carries, shape
            ``(n_links,)``.
        wall_geometry: ``"halfway"`` or ``"bouzidi"``.
        lattice_units: Integer link vectors, shape ``(Q, D)``. Required for
            ``"bouzidi"``.
        domain_decomposition: The layout, passed to the bounce-back.
        wall_flux: The constant flux of temperature into the fluid.

    References:
        - [@Li2026, Sec. 4.2.2]: bounce-back plus flux, the M-scheme, and ``F = 0`` for
          Neumann.
    """

    DISPLAY: ClassVar[BoundaryDisplayStyle] = BoundaryDisplayStyle(
        key="adiabatic",
        label="adiabatic",
        color="#54A24B",
        hatch="xx",
        fill_interior=False,
    )

    links: BoundaryLinkSet
    flux_share: torch.Tensor
    wall_geometry: str = "halfway"
    lattice_units: torch.Tensor | None = None
    domain_decomposition: DomainDecomposition | None = None
    wall_flux: float = 0.0

    def _wall_link_geometry(self) -> str:
        return self.wall_geometry

    def apply(
        self,
        g_dist: torch.Tensor,
        *,
        energy_per_temperature_flux: torch.Tensor,
        **_kwargs: object,
    ) -> torch.Tensor:
        """
        Apply bounce-back plus the flux increment to the energy population.

        Args:
            g_dist: The energy population after the stream, shape ``(B, Q, *grid)``.
            energy_per_temperature_flux: The energy that ``G`` holds for a unit flux of
                temperature, shape ``(B, 1, *spatial)``.
            **_kwargs: Ignored. The wall accepts the arguments that other walls read.

        Returns:
            The population after bounce-back and the flux increment.
        """
        if self.links.is_empty():
            return g_dist
        return self._robin_g(g_dist, self.wall_flux, energy_per_temperature_flux)


@dataclass
class RobinWall(_ThermalGLinkPostStream):
    r"""
    Linear surface-reaction Robin wall for the energy population ``G``.

    [@Li2026, Sec. 4.2.2 and 5.3]: bounce-back plus

    .. math::

        F(T) = k_r \bigl(T_{\mathrm{eq}} - T\bigr),
        \qquad
        \Delta h_{\mathrm{flux}} = F\,\Delta t / \Delta x,

    a flux of temperature into the fluid (``k_r`` is a speed). ``T`` is sampled at the
    fluid link nodes in the lattice frame. ``G`` receives the energy that the flux
    carries, ``2 rho C_v F``
    (:meth:`~neurde.physics_schemes.compressible_fluids.physics.CompressibleFluids.energy_population_per_temperature_flux`).
    The manager normalizes ``T_eq``, and the wall stores ``reaction_rate`` and
    ``equilibrium_temperature`` in the lattice frame. Bouzidi geometry uses the M-scheme
    [@Li2026] for ``q ≠ 1/2``.

    Args:
        links: The fluid-solid links of the wall.
        flux_share: The share of the flux increment that each link carries, shape
            ``(n_links,)``.
        reaction_rate: The speed ``k_r``, in the lattice frame.
        equilibrium_temperature: The temperature ``T_eq``, in the lattice frame.
        wall_geometry: ``"halfway"`` or ``"bouzidi"``.
        lattice_units: Integer link vectors, shape ``(Q, D)``. Required for
            ``"bouzidi"``.
        domain_decomposition: The layout, passed to the bounce-back.

    References:
        - [@Li2026, Sec. 4.2.2 and 5.3]: Robin / Damköhler CD validation.
    """

    DISPLAY: ClassVar[BoundaryDisplayStyle] = BoundaryDisplayStyle(
        key="robin",
        label="robin",
        color="#4C78A8",
        hatch="..",
        fill_interior=False,
    )

    links: BoundaryLinkSet
    flux_share: torch.Tensor
    reaction_rate: float
    equilibrium_temperature: float
    wall_geometry: str = "halfway"
    lattice_units: torch.Tensor | None = None
    domain_decomposition: DomainDecomposition | None = None

    def _wall_link_geometry(self) -> str:
        return self.wall_geometry

    def apply(
        self,
        g_dist: torch.Tensor,
        *,
        energy_per_temperature_flux: torch.Tensor,
        temperature: torch.Tensor | None = None,
        **_kwargs: object,
    ) -> torch.Tensor:
        """
        Apply bounce-back plus the Robin flux increment to the energy population.

        Args:
            g_dist: The energy population after the stream, shape ``(B, Q, *grid)``.
            energy_per_temperature_flux: The energy that ``G`` holds for a unit flux of
                temperature, shape ``(B, 1, *spatial)``.
            temperature: The temperature field, shape ``(B, 1, *spatial)``. Required.
            **_kwargs: Ignored. The wall accepts the arguments that other walls read.

        Returns:
            The population after bounce-back and the flux increment.

        Raises:
            ValueError: If ``temperature`` is not set.
        """
        if self.links.is_empty():
            return g_dist
        if temperature is None:
            raise ValueError("RobinWall requires observables temperature")
        T_link = self._at_fluid_links(temperature)
        wall_flux = self.reaction_rate * (self.equilibrium_temperature - T_link)
        return self._robin_g(g_dist, wall_flux, energy_per_temperature_flux)
