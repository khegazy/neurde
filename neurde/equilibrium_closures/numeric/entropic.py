# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define Entropic, the closed-form entropic equilibrium.

The population is the product over the axes of a per-axis factor, times the density and
the lattice weights.

The file is separate because the registry and ``plugins.py`` load one equilibrium per
file. ``solver.lbm.forcing.build`` imports the class by name.
"""

from __future__ import annotations

import functools

import torch

from neurde.config.components.closure import EntropicClosure
from neurde.equilibrium_closures.base_equilibrium import BaseEquilibrium
from neurde.equilibrium_closures.registry import register_equilibrium
from neurde.fields import Fields
from neurde.utils.newton.warm_start import BULK, LambdaWarmStart
from neurde.utils.tensor import mul_unless_tracked


@register_equilibrium("entropic")
class Entropic(BaseEquilibrium[EntropicClosure]):
    """
    The closed-form entropic equilibrium of the lattice Boltzmann method.

    The class computes the product-form equilibrium of the entropic formulation by
    Karlin. It is an equilibrium and not a collision model. The code multiplies the
    per-axis factors one at a time. So no ``(B, Q, D, *spatial)`` tensor is alive, only
    ``(B, Q, *spatial)`` ones.

    Attributes:
        cell_local: True. The equilibrium of a cell depends on the observables of that cell
            alone.
        reads: The observables the equilibrium reads: ``density``, ``velocity`` and
            ``temperature``.
    """

    cell_local = True
    reads = frozenset({"density", "velocity", "temperature"})

    def equilibrium(
        self, fields: Fields, *, warm_start: str | LambdaWarmStart | None = BULK
    ) -> None:
        """
        Compute the entropic equilibrium and write it to ``fields.dists``.

        The population is the density times the lattice weights times the product over
        the axes of :meth:`_axis_factor`. The method fuses the three products in place
        when no buffer is an autograd node, as in a simulation. It works out of place
        when gradients can flow through the density or the product.

        Args:
            fields: The carrier. The method reads its observables and writes its
                populations in place.
            warm_start: Ignored. A closed form has no solve.
        """
        del warm_start
        observables = fields.observables
        density = observables["density"]
        velocity = self.equilibrium_velocity(fields)

        # Reshape lattice weights 'w' for the final Feq calculation.
        # self.lattice_weights shape: (Q,) -> (1, Q, 1, ..., 1)
        # weights_shape = [1, self.Q] + [1] * len(spatial_dims)
        lattice_weights_broadcast = self.lattice.weights(observables["temperature"])

        f_product = functools.reduce(
            mul_unless_tracked,
            (
                self._axis_factor(velocity[:, d : d + 1], d)
                for d in range(self.context.grid.D)
            ),
        )

        # --- Calculate Final Equilibrium Distribution (Feq) ---
        # Broadcasting shapes:
        # rho:                       (batch, 1, ...)
        # lattice_weights_broadcast: (1,     Q, ...)
        # f_product:                 (batch, Q, ...)
        # -> Feq:                    (batch, Q, ...)
        # Fuse ρ · w · product. In-place when buffers are not autograd nodes
        # (simulate); out-of-place when grads may flow through density/product.
        feq = mul_unless_tracked(
            mul_unless_tracked(f_product, lattice_weights_broadcast),
            density,
        )
        fields.dists[self.equilibrium_key] = feq

    @functools.cached_property
    def axis_exponents(self) -> tuple[torch.Tensor, ...] | None:
        """
        The index ``c + 1`` of the abscissa of each channel, per axis, or ``None``.

        Per axis the index is a ``(Q,)`` tensor of the position of the abscissa ``c``
        among ``(-1, 0, 1)``. The value is ``None`` when a link is longer than a cell or
        fractional. The factor is then a power and not a choice of three values. The
        property finds the value once.
        """
        c = self.lattice.grad_abscissae.to(self.numeric.device)
        if not bool(((c == -1) | (c == 0) | (c == 1)).all()):
            return None
        return tuple((c[:, d] + 1).to(torch.long) for d in range(c.shape[1]))

    def _axis_factor(self, u_d: torch.Tensor, axis: int) -> torch.Tensor:
        """
        Return the entropic factor of one axis.

        The factor is ``(2 - sqrt(1 + 3 u^2)) * ((2 u + sqrt(1 + 3 u^2)) / (1 - u))^c``,
        with ``u`` the velocity component and ``c`` the abscissa of the channel along
        the axis. On a lattice whose links are at most one cell long, ``c`` is ``-1``,
        ``0`` or ``1``. The method computes the three values of the factor on
        ``(B, 1, *spatial)`` and each channel picks its own. A power with a tensor
        exponent would be a generic ``exp`` and ``log`` of a field of ``Q`` channels.

        Args:
            u_d: The velocity component along the axis, shape ``(B, 1, *spatial)``.
            axis: Index of the axis.

        Returns:
            The factor, shape ``(B, Q, *spatial)``.
        """
        sqrt_term = torch.sqrt(1.0 + 3.0 * (u_d * u_d))
        denom = 1.0 - u_d
        denom = torch.where(denom.abs() < self.numeric.eps, self.numeric.eps, denom)
        base = (2.0 * u_d + sqrt_term) / denom
        factor = 2.0 - sqrt_term
        picks = self.axis_exponents
        if picks is None:
            c_d = self.lattice.grad_abscissae[:, axis].to(self.numeric.device)
            c_d = c_d.view(1, self.lattice.Q, *([1] * (u_d.ndim - 2)))
            return mul_unless_tracked(torch.pow(base, c_d), factor)
        values = torch.cat([factor / base, factor, factor * base], dim=1)
        return values.index_select(1, picks[axis])
