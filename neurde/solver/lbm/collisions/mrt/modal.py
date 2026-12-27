# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The linear collision operator of a population, one rate per moment.

``MRT`` in ``mrt.py`` calls the operator. It takes tensors and a ``MRTCollision`` and
needs neither ``Fields`` nor the collision registry. So it stays apart from the
collision, and its tests run it alone.

A collision that is linear in the populations takes the departure from equilibrium to
moments. It scales each moment by a factor of its own relaxation and takes the result
back::

    M^-1 diag(g(omega_k)) M (f - feq)

Here ``omega_k`` is the rate of mode ``k`` as a fraction of the step
(``dt / (t + dt / 2)``, ``1 / tau`` on the lattice). The factor ``g`` is what the
caller needs of it. It is ``omega`` for the relaxation of the lattice
and ``1 - omega`` for the collided population. It is another function for every other
map that the finite-volume step makes of the same departure.

The hydrodynamic modes (:mod:`~neurde.solver.lbm.collisions.common.moment_bases`) have
the rate that the physics asks for. So the transport coefficients are those of BGK, and
a source built for BGK is delivered as it is. The modes with a rate of their own have a
fixed fraction of the step. They are the ghost modes and, for the orthogonal basis, the
bulk mode ``e``.

If every mode has the rate of the physics, the operator is BGK. The code writes the
operator as BGK plus a correction on the few modes that have a rate of their own::

    g(omega) d + M^-1_G (g(omega_G) - g(omega)) (M_G d)

The correction lies entirely in the ghost subspace. So it moves no mass, momentum or
stress.

* ``hermite`` and ``orthogonal`` take the moments in the frame of the lattice. The first
  uses the Hermite polynomials of the abscissae (the regularized collision at ghost rate
  1, [@Latt2006]). The second uses the classical D2Q9 moments of [@Lallemand2000].
  Their ghost correction is not Galilean invariant. A velocity moves part of
  the stress into the third order modes. The correction then drops or damps them as
  ghosts.
* ``central_hermite`` takes the Hermite moments *central*. They are about the velocity
  of the populations, relative to the shift of the lattice (``w = u - U``, so a lattice
  shifted to the flow sees ``w = 0``). Relaxing central moments is relaxing raw moments
  toward an equilibrium that depends on the stress departure times ``w`` [@Asinari2008].
  That keeps the collision Galilean invariant, so the ghost correction of a state is the
  same in every frame. A moment about ``w`` is the Hermite moment at rest taken through
  one triangular shift per axis (the polynomials are an Appell sequence). So it holds
  for every product velocity set, at the cost of two ``(Q, Q)`` products and ``2 D``
  shifts of ``Q`` coefficients per cell. With the ghost modes at rate 1 it is the
  recursive regularized collision [@Malaspinas2015; @Hosseini2019b]. The
  temperature does not enter. The departure is from the ``feq`` of the physics, which
  carries the local temperature. The modes are the Hermite polynomials at the reference
  temperature of the lattice.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Literal, cast, override

import torch
from torch import Tensor, nn

from neurde.config.collisions.common.moment_bases import MRTBasis
from neurde.config.collisions.mrt.mrt import MRTCollision
from neurde.solver.lbm.collisions.common.moment_bases import (
    MomentBasis,
    ProductHermite,
    lallemand_luo,
    product_hermite,
    shift_along_axis,
)
from neurde.utils.differences import jacobian

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.lattice import Lattice

STRESS_ORDER = 2
"""The Hermite order of the modes that carry the stress."""

DEFAULT_GHOST_RATE = 1.0
"""The rate at which ghost modes relax unless the config says otherwise: fully, so their
departure from equilibrium is projected out."""

BULK_MODE = "e"
"""The orthogonal basis's trace of the stress: with the shear modes it fixes the bulk
viscosity, so it relaxes at the physics' rate unless a rate is stated."""

type RateFactor = Callable[[Tensor], Tensor]
"""A factor of a mode's rate ``omega``: what the caller scales the mode's departure
by."""


def ghost_rate_of(config: MRTCollision) -> float | Literal["shear"]:
    """
    Return the rate of the ghost modes that the ``collision:`` block states.

    Args:
        config: The ``collision:`` block.

    Returns:
        ``DEFAULT_GHOST_RATE`` when the block states no rate, so the modes are projected
        out. Otherwise the stated rate, which can be ``"shear"`` for the rate of the
        stress.
    """
    return DEFAULT_GHOST_RATE if config.ghost_rate is None else config.ghost_rate


def rates_of_own(
    names: tuple[str, ...],
    ghost: tuple[int, ...],
    stated: Mapping[str, float],
    ghost_rate: float | str,
) -> list[tuple[int, float]]:
    """
    List the modes that have a rate of their own, with their rates.

    The stated modes come first by name. The ghost modes follow at ``ghost_rate``,
    unless it is ``"shear"``.

    Args:
        names: The name of each mode, in the order of the basis rows.
        ghost: The indices of the ghost modes.
        stated: The rate of each mode that the config names, by mode name.
        ghost_rate: The rate of the ghost modes. ``"shear"`` leaves them at the rate of
            the stress.

    Returns:
        The pairs ``(mode index, rate)``, in mode order.
    """
    own: list[tuple[int, float]] = []
    for index, name in enumerate(names):
        if name in stated:
            own.append((index, stated[name]))
        elif index in ghost and ghost_rate != "shear":
            own.append((index, float(ghost_rate)))
    return own


def rates_of_orders(
    hermite: ProductHermite, order_rates: Mapping[int, float]
) -> dict[str, float]:
    """
    Return the rate of each ghost mode from the rate of its Hermite order.

    Args:
        hermite: The Hermite basis of the lattice.
        order_rates: The rate of each Hermite order, as ``collision.order_rates`` states
            it.

    Returns:
        The rate of each ghost mode of a stated order, by mode name.

    Raises:
        ValueError: If ``order_rates`` names an order that is not a ghost order.
    """
    ghost_orders = {hermite.orders[i] for i in hermite.ghost}
    unknown = sorted(set(order_rates) - ghost_orders)
    if unknown:
        raise ValueError(
            f"collision.order_rates names the orders {unknown}; the orders "
            f"{sorted(set(hermite.orders) - ghost_orders)} relax at the rate of the "
            f"stress and the lattice has the ghost orders {sorted(ghost_orders)}."
        )
    return {
        hermite.names[i]: order_rates[hermite.orders[i]]
        for i in hermite.ghost
        if hermite.orders[i] in order_rates
    }


class ModalRelaxation(nn.Module):
    """
    The modes of a lattice and the rates of those with a rate of their own.

    The module docstring describes the operator.

    Args:
        numeric: The device, precision and guards of the run.
        lattice: The velocity set of the population.
        config: The ``collision:`` block. It gives the ``basis`` and the rates
            ``ghost_rate``, ``order_rates`` (the Hermite bases) and ``rates`` (the
            orthogonal basis).

    Raises:
        ValueError: If ``collision.rates`` names a mode that relaxes at the rate of the
            stress.

    Attributes:
        central: Whether the modes are the Hermite ones about the velocity of the
            populations.
        has_own_rates: Whether any mode has a rate of its own.
        own_rates: The rate of each mode that has one. In the frame of the lattice the
            shape is ``(G,)``. When central the shape is ``(n, ..., n)`` and the rate is
            0 elsewhere.
        own_mask: When central, a tensor of shape ``(n, ..., n)`` that is 1 on the modes
            that have a rate of their own.
        moments_forward: The rows of the basis that have a rate of their own. In the
            frame of the lattice the shape is ``(G, Q)``. When central the shape is
            ``(Q, Q)`` and the rows are all the Hermite modes.
        moments_inverse: The matching columns of the inverse. In the frame of the
            lattice the shape is ``(Q, G)``. When central the shape is ``(Q, Q)``.
        nodes: When central, the abscissae of the lattice before its shift, shape
            ``(Q, D)``.
        dimension: The number of spatial axes.
        nodes_per_axis: The number of velocity nodes along each axis.
        inverse_root_temperature: The value ``1 / sqrt(theta)``, with ``theta`` the
            reference temperature of the lattice.
        stress_rows: When central, the modes of Hermite order 2, as rows of
            ``moments_forward``.
        stress_axes: When central, the axes ``(a, b)`` of each of those modes. The case
            ``a == b`` is ``He_2`` along one axis and ``a < b`` is the product of two
            ``He_1``. The mode is then the stress component ``a_ab / theta``.
        rest_mass: What the sum of the populations lacks of the mass when they are
            stored as ``f - w``, for low precision
            (:class:`~neurde.physics_schemes.common.capabilities.ShiftedPopulations`,
            [@Lehmann2022]). It
            is the sum of the rest over the links. The velocity that the central moments
            are about is the momentum over the mass.
    """

    central: bool
    has_own_rates: bool
    own_rates: Tensor
    own_mask: Tensor
    moments_forward: Tensor
    moments_inverse: Tensor
    nodes: Tensor
    dimension: int
    nodes_per_axis: int
    inverse_root_temperature: float
    stress_rows: list[int]
    stress_axes: list[tuple[int, int]]
    rest_mass: Tensor | float = 0.0

    def __init__(
        self, numeric: Numeric, lattice: Lattice, config: MRTCollision
    ) -> None:
        super().__init__()
        self.numeric = numeric
        basis = config.basis
        self.stress_rows, self.stress_axes = [], []
        self.central = basis == MRTBasis.CENTRAL_HERMITE
        ghost_rate = ghost_rate_of(config)
        if basis == MRTBasis.ORTHOGONAL:
            modes: MomentBasis = lallemand_luo(lattice)
            stated = dict(config.rates or {})
            free = {modes.names[i] for i in modes.ghost} | {BULK_MODE}
            unknown = sorted(set(stated) - free)
            if unknown:
                raise ValueError(
                    f"collision.rates names {unknown}, which relax at the rate of the "
                    f"stress; the modes with a rate of their own are {sorted(free)}."
                )
        else:
            modes = product_hermite(lattice)
            stated = rates_of_orders(modes, config.order_rates or {})
        own = rates_of_own(modes.names, modes.ghost, stated, ghost_rate)

        if self.central and isinstance(modes, ProductHermite):
            hermite = modes
            dense = torch.zeros(len(hermite.names), dtype=torch.float64)
            for index, rate in own:
                dense[index] = rate
            shape = (hermite.n,) * hermite.D
            self.dimension, self.nodes_per_axis = hermite.D, hermite.n
            self.inverse_root_temperature = hermite.inverse_root_temperature
            self.register_buffer("own_rates", numeric.tensor(dense.view(shape)))
            self.register_buffer(
                "own_mask", numeric.tensor((dense > 0).double().view(shape))
            )
            self.register_buffer("moments_forward", numeric.tensor(hermite.forward))
            self.register_buffer("moments_inverse", numeric.tensor(hermite.inverse))
            self.register_buffer("nodes", numeric.tensor(hermite.nodes))
            for row, exponents in enumerate(
                itertools.product(range(hermite.n), repeat=hermite.D)
            ):
                if sum(exponents) == STRESS_ORDER:
                    axes = [a for a, e in enumerate(exponents) for _ in range(e)]
                    self.stress_rows.append(row)
                    self.stress_axes.append((axes[0], axes[1]))
        else:
            rows = [index for index, _ in own]
            self.register_buffer("moments_forward", numeric.tensor(modes.forward[rows]))
            self.register_buffer(
                "moments_inverse", numeric.tensor(modes.inverse[:, rows])
            )
            self.register_buffer("own_rates", numeric.tensor([rate for _, rate in own]))
        self.has_own_rates = bool(own)

    def relax(
        self,
        populations: Tensor,
        departure: Tensor,
        omega: Tensor,
        factor: RateFactor,
    ) -> Tensor:
        """
        Scale a departure mode by mode through a rate factor.

        The result is ``M^-1 diag(factor(omega_k)) M departure``.

        Args:
            populations: The populations, shape ``(B, Q, *spatial)``. They give the
                velocity that the central moments are about.
            departure: The departure from equilibrium, shape ``(B, Q, *spatial)``.
            omega: The rate of the hydrodynamic modes, shape ``(B, 1, *spatial)`` or
                anything that broadcasts to it.
            factor: The map ``g`` from a rate to the factor that scales the departure.

        Returns:
            The scaled departure, shape ``(B, Q, *spatial)``.
        """
        scaled = factor(omega) * departure
        if not self.has_own_rates:
            return scaled
        if self.central:
            return scaled + self.central_correction(
                populations, departure, omega, factor
            )
        moments = torch.einsum("gq,bq...->bg...", self.moments_forward, departure)
        trailing = [1] * (departure.ndim - 2)
        own = factor(self.own_rates).view(1, -1, *trailing)
        return scaled + torch.einsum(
            "qg,bg...->bq...", self.moments_inverse, (own - factor(omega)) * moments
        )

    def shift_velocity(self, populations: Tensor) -> Tensor:
        """
        Return the velocity of the populations relative to the shift of the lattice.

        The central moments are about this velocity.

        Args:
            populations: The populations, shape ``(B, Q, *spatial)``.

        Returns:
            The velocity, shape ``(B, D, *spatial)``.
        """
        return torch.einsum("bq...,qd->bd...", populations, self.nodes) / (
            populations.sum(dim=1, keepdim=True) + self.rest_mass
        )

    def hybrid_stress_correction(
        self,
        populations: Tensor,
        departure: Tensor,
        time_scale: Tensor,
        sigma: float,
    ) -> Tensor:
        """
        Return the populations that swap in the stress of the hybrid collision.

        The hybrid stress replaces the stress of the departure. The correction ``f_s``
        has the central stress modes
        ``(1 - sigma) (-rho tau (d_a u_b + d_b u_a) / theta - a_ab / theta)`` [@Jacob2018, Eqs. 31, 36]. The third and fourth
        order modes follow from them by the recursion of the central frame.

        Here ``tau`` is ``time_scale``, the time with which the departure of the stored
        populations is relaxed. Their stress is ``-2 rho theta tau S``. The strain rate
        ``S`` is the periodic central difference of the velocity, over cells of unit
        length. The departure has no mass and no momentum, so its central stress is the
        one at rest. The hybrid collision is the collision of the populations plus
        ``(1 - omega)`` of the correction, collided as the departure is.

        Args:
            populations: The populations, shape ``(B, Q, *spatial)``.
            departure: The departure from equilibrium, shape ``(B, Q, *spatial)``.
            time_scale: The time ``tau``, shape ``(B, 1, *spatial)``.
            sigma: The weight of the stress of the populations in the mix, from 0 to 1.

        Returns:
            The correction, shape ``(B, Q, *spatial)``.
        """
        D, n = self.dimension, self.nodes_per_axis
        batch, spatial = populations.shape[0], populations.shape[2:]
        velocity = self.shift_velocity(populations)
        gradient = jacobian(velocity, periodic=(True,) * D, spacing=(1.0,) * D)
        density = populations.sum(dim=1, keepdim=True) + self.rest_mass
        own = torch.einsum(
            "mq,bq...->bm...", self.moments_forward[self.stress_rows], departure
        )
        gradient_stress = torch.stack(
            [
                -density[:, 0]
                * time_scale[:, 0]
                * (gradient[:, a, b] + gradient[:, b, a])
                for a, b in self.stress_axes
            ],
            dim=1,
        )
        x = departure.new_zeros(batch, n**D, *spatial)
        x[:, self.stress_rows] = (1.0 - sigma) * (gradient_stress - own)
        x = x.reshape(batch, *([n] * D), *spatial)
        scaled = velocity * self.inverse_root_temperature
        for d in range(D):
            x = shift_along_axis(x, -scaled[:, d], 1 + d)
        # The number of moments is written out: a tensor of no cell has no size to infer.
        return torch.einsum(
            "qm,bm...->bq...", self.moments_inverse, x.reshape(batch, n**D, *spatial)
        )

    def central_correction(
        self,
        populations: Tensor,
        departure: Tensor,
        omega: Tensor,
        factor: RateFactor,
    ) -> Tensor:
        """
        Return the correction of the modes that have a rate of their own.

        The correction is ``sum_g (g(omega_g) - g(omega)) c_g psi_g``. The ``c_g`` are
        the central Hermite moments of the departure on the modes that have a rate of
        their own. Each is scaled by how far its factor is from the hydrodynamic one.
        The duals ``psi_g`` take the result back to populations. The central moments
        about ``w`` are the Hermite moments at rest taken through a shift by ``w`` on
        each axis. The velocity ``w`` is that of the populations over the shift of the
        lattice. The way back is the shift by ``-w``.

        Args:
            populations: The populations, shape ``(B, Q, *spatial)``.
            departure: The departure from equilibrium, shape ``(B, Q, *spatial)``.
            omega: The rate of the hydrodynamic modes, shape ``(B, 1, *spatial)``.
            factor: The map ``g`` from a rate to the factor that scales the departure.

        Returns:
            The correction, shape ``(B, Q, *spatial)``.
        """
        D, n = self.dimension, self.nodes_per_axis
        batch, spatial = populations.shape[0], populations.shape[2:]
        scaled = self.shift_velocity(populations) * self.inverse_root_temperature

        x = torch.einsum("mq,bq...->bm...", self.moments_forward, departure)
        x = x.reshape(batch, *([n] * D), *spatial)
        for d in range(D):
            x = shift_along_axis(x, scaled[:, d], 1 + d)
        trailing = (1,) * len(spatial)
        x = (
            x
            * self.own_mask.view(1, *([n] * D), *trailing)
            * (
                factor(self.own_rates).view(1, *([n] * D), *trailing)
                - factor(omega).view(batch, *([1] * D), *spatial)
            )
        )
        for d in range(D):
            x = shift_along_axis(x, -scaled[:, d], 1 + d)
        # The number of moments is written out: a tensor of no cell has no size to infer.
        return torch.einsum(
            "qm,bm...->bq...", self.moments_inverse, x.reshape(batch, n**D, *spatial)
        )

    def hybrid_flops(self, n_cells: int, Q: int) -> int:
        """
        Count the floating-point operations of the hybrid stress correction.

        The count covers the velocity, its gradient, the stress modes of the departure
        and of the difference, the shifts, and the way back to populations.

        Args:
            n_cells: The number of cells.
            Q: The number of links of the lattice.

        Returns:
            The operation count for :meth:`hybrid_stress_correction`.
        """
        D, n, S = self.dimension, self.nodes_per_axis, len(self.stress_rows)
        return n_cells * (
            2 * Q * D + 4 * D * D + 2 * Q * S + 6 * S + 2 * D * (n + 2) + 2 * Q * Q
        )

    def flops(self, n_cells: int, Q: int) -> int:
        """
        Count the floating-point operations of the correction on the own-rate modes.

        Args:
            n_cells: The number of cells.
            Q: The number of links of the lattice.

        Returns:
            The operation count. It is 0 when no mode has a rate of its own.
        """
        if not self.has_own_rates:
            return 0
        if self.central:
            D, n = self.dimension, self.nodes_per_axis
            return n_cells * Q * (4 * Q + 2 * D * (n + 2) + 6)
        return n_cells * self.own_rates.numel() * (4 * Q + 2)


class ModalRelaxationSet(nn.ModuleDict):
    """
    The :class:`ModalRelaxation` of each population, by label.

    A ``ModuleDict`` registers the operators as submodules. The ``__getitem__`` reads
    them back as :class:`ModalRelaxation` and not as ``Module``. Populations on one
    lattice get one operator.

    Args:
        numeric: The device, precision and guards of the run.
        lattices: The lattice of each population, by label.
        config: The ``collision:`` block.
    """

    def __init__(
        self,
        numeric: Numeric,
        lattices: Mapping[str, Lattice],
        config: MRTCollision,
    ) -> None:
        built: dict[int, ModalRelaxation] = {}
        super().__init__(
            {
                label: built.setdefault(
                    id(lattice), ModalRelaxation(numeric, lattice, config)
                )
                for label, lattice in lattices.items()
            }
        )

    @override
    def __getitem__(self, key: str) -> ModalRelaxation:
        return cast("ModalRelaxation", super().__getitem__(key))
