# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The bar-plus cell populations of the DUGKS face-flux scheme.

The bar-plus populations are the half-step populations ``phi + (dt / 4) Omega`` of
[@Kallikounis2022, Sec. III B, Eq. 46].
The face pass reconstructs its interface values from them.

The file is separate because only the DUGKS transport builds them. The collide that every
transport shares is
:class:`~neurde.solver.finite_volume.collision.collision.FiniteVolumeCollision`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

from neurde.fields import Fields
from neurde.solver.finite_volume.collision.relaxation import bar_plus_coefficients
from neurde.solver.finite_volume.forcing.sources.momentum import bar_source_coeff
from neurde.units.relaxation import step_rate

if TYPE_CHECKING:
    from neurde.config.components.forcing import ForceCentering
    from neurde.solver.finite_volume.physics.base import HeatFlux

Tensor = torch.Tensor


def bar_plus_from_tilde(
    fields: Fields,
    equilibria: Mapping[str, Tensor],
    *,
    heat: HeatFlux | None,
    taus: Mapping[str, Tensor],
    mass_label: str,
    dt: float | Tensor,
    sources: Mapping[str, Tensor] | None = None,
    force_centering: ForceCentering = "explicit",
) -> dict[str, Tensor]:
    """
    Fuse the Eq. 39 inversion with Eq. 46 on the cell tilde populations.

    The result is the bar-plus ``phi + (dt / 4) Omega`` from ``tilde = phi - (dt / 2) Omega``.
    It equals inverting the tilde transform and then applying the bar-plus of [@Kallikounis2022, Eq. 46]. The inversion is
    [@Kallikounis2022, Eq. 39].
    The algebra collapses into one pair of coefficients of the step rate
    (:func:`~neurde.solver.finite_volume.collision.relaxation.bar_plus_coefficients`). Both stay finite
    when ``tau`` is tiny.

    The function reads the tilde ``fields.dists``, the viscous times *taus*, the cell
    *equilibria* and the *heat* flux. The bar-plus bakes in the staged *sources* unless
    *force_centering* is ``"characteristic"``. That mode defers them to the two-end samples
    of the face pass ([@Wu2016, Eqs. 18-19]).

    Args:
        fields: Cell fields. ``fields.dists`` holds the tilde populations by label.
        equilibria: Cell equilibria by population label
            (:meth:`~neurde.solver.finite_volume.populations.kinetics.Kinetics.cell_equilibria_for_collide`).
            Its keys set the labels of the result.
        heat: Heat flux of the populations
            (:meth:`~neurde.solver.finite_volume.physics.base.FiniteVolumePhysics.heat_flux`).
            ``None`` at ``Pr = 1``.
        taus: Viscous time of every population by label
            (:meth:`~neurde.solver.finite_volume.collision.collision.FiniteVolumeCollision.population_taus`).
            The other populations share the time of the *mass_label* population unless the physics
            gives them their own.
        mass_label: Label of the mass population.
        dt: Step length. A Python float or the 0-d ``Tensor`` of the trial.
        sources: Staged population sources by label. ``None`` means no sources.
        force_centering: Force centering of the run. ``"characteristic"`` leaves the
            *sources* out of the bar-plus.

    Returns:
        The bar-plus populations ``f^+`` and ``g^+`` by label.
    """
    tau = taus[mass_label]
    # Fused [@Kallikounis2022, Eqs. 39 and 46]: bar-plus directly from tilde.
    a, b = bar_plus_coefficients(step_rate(tau, dt))
    bar_plus = {}
    for label in equilibria:
        a_label, b_label = (
            (a, b)
            if taus[label] is tau
            else bar_plus_coefficients(step_rate(taus[label], dt))
        )
        bar_plus[label] = a_label * fields.dists[label] + b_label * equilibria[label]
    if heat is not None:
        # the heat flux relaxes at tau_2, so its share of the bar-plus has that tau
        shift = bar_plus_coefficients(step_rate(heat.tau, dt))[0] - a
        for label, part in heat.parts.items():
            bar_plus[label] = bar_plus[label] + shift * part
    if sources and force_centering != "characteristic":
        s_coeff = bar_source_coeff(tau, dt)
        for label, source in sources.items():
            coefficient = (
                s_coeff if taus[label] is tau else bar_source_coeff(taus[label], dt)
            )
            bar_plus[label] = bar_plus[label] + coefficient * source
    return bar_plus
