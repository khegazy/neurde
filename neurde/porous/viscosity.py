# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The viscous side of a homogenized medium on the finite-volume step.

The file holds ``PorousViscosity``, the ratio of the effective viscosity of the medium to
the viscosity of the fluid, and the force that corrects the viscous stress. It is a separate
file because ``AddedViscosity`` takes its ratio as an input and the solver builds it from the
physics and the case, so the force stays out of the closure that adds viscous time.

The step carries the pore variables of [@Gusev2026]. They are the conserved mass
per bulk volume ``eps rho`` and the pore velocity ``w = u / eps`` of the superficial
velocity ``u``. Relaxing them by BGK gives the stress ``d_j(eps nu_e rho (d_j w_i + d_i
w_j))``. The volume-averaged momentum equation [@Whitaker1969] has
``d_j(nu_e rho (d_j u_i + d_i u_j))`` for ``u = eps w``. The difference is a force,

``F_i = d_j(rho nu_e (w_i d_j eps + w_j d_i eps))``,

which :meth:`PorousViscosity.source` states.

The effective viscosity of the medium (``nu_e = J nu``,
:func:`~neurde.subgrid.effective.bruggeman_ratio`) enters both. The viscous time that it
raises is the one that :class:`~neurde.solver.finite_volume.subgrid.added.AddedViscosity` adds. The
force differentiates ``nu_e``. The pressure that the walls of the pores take is in the face
flux and is not a source
(:func:`~neurde.porous.face_flux.through_the_pores`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from neurde.physics_schemes.base.moment_source import MomentSource
from neurde.subgrid.effective import bruggeman_ratio

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.config.components.subgrid import BruggemanEffectiveViscosity
    from neurde.context.numeric import Numeric
    from neurde.physics_schemes.base.physics import Gradient
    from neurde.porous.physics import PorousPhysics

type Tensor = torch.Tensor


class PorousViscosity:
    """
    The viscosity of a medium: its ratio to the fluid's, and a force.

    The force corrects the stress. It makes the stress of the pore variables the
    volume-averaged stress.

    Args:
        numeric: The run's single :class:`~neurde.context.numeric.Numeric`.
        physics: The physics. It gives the dynamic viscosity of its fluid.
        effective: The effective viscosity model of the medium. ``None`` for the viscosity
            of the fluid.
        mass_observable: The name of the conserved mass observable, ``eps rho``.
    """

    def __init__(
        self,
        numeric: Numeric,
        physics: PorousPhysics,
        effective: BruggemanEffectiveViscosity | None,
        *,
        mass_observable: str,
    ) -> None:
        self.numeric = numeric
        self.physics = physics
        self.mass_observable = mass_observable
        self.effective = effective

    def ratio(self, observables: Mapping[str, Tensor]) -> Tensor | None:
        """
        Compute the ratio ``nu_e / nu`` of each cell.

        Args:
            observables: The observables of the cells. They hold the porosity.

        Returns:
            The ratio. ``None`` where the medium has no effective viscosity, which is the
            viscosity of the fluid.
        """
        if self.effective is None:
            return None
        return bruggeman_ratio(
            observables[self.effective.porosity_observable], self.effective
        )

    def source(
        self, observables: Mapping[str, Tensor], gradient: Gradient
    ) -> MomentSource:
        """
        Compute the force ``d_j(rho nu_e (w_i d_j eps + w_j d_i eps))`` of the cells.

        Here ``rho`` is the density of the fluid, ``(eps rho) / eps``.

        Args:
            observables: The observables of the cells. They hold the mass, the pore velocity
                and the porosity.
            gradient: The spatial gradient of a one-channel field, with one channel for
                each axis.

        Returns:
            The force as the ``force`` of a moment source, ``(B, D, *spatial)``.
        """
        porosity = self.numeric.clamp_floor(observables["porosity"])
        slope = gradient(porosity)
        pore = observables["velocity"]
        flux = self.physics.dynamic_viscosity(
            observables[self.mass_observable] / porosity
        )
        ratio = self.ratio(observables)
        if ratio is not None:
            flux = flux * ratio
        dim = pore.shape[1]
        rows = []
        for i in range(dim):
            row = torch.zeros_like(flux)
            for j in range(dim):
                stress = flux * (
                    pore[:, i : i + 1] * slope[:, j : j + 1]
                    + pore[:, j : j + 1] * slope[:, i : i + 1]
                )
                row = row + gradient(stress)[:, j : j + 1]
            rows.append(row)
        return MomentSource(force=torch.cat(rows, dim=1))
