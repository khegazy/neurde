# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Discrete moment probes for finite-volume population forcing (JFM / Wu audits).

The body force on populations is [@Li2023, Eq. 2.20]. Audits use the same microvelocity ``ξ`` as
:mod:`neurde.solver.finite_volume.forcing.sources.hermite` (``peculiar + bulk``). Wu :mod:`neurde.solver.finite_volume.forcing.sources.momentum` sources use bare
``lattice.lattice`` velocities for the momentum contraction (Wu et al. 2016).
"""

from __future__ import annotations

from dataclasses import dataclass

from neurde.lattice import Lattice
from torch import Tensor


@dataclass(frozen=True, slots=True)
class PopulationMoments:
    """Low-order discrete moments of unprefactored population sources ``S_i``."""

    zeroth: Tensor
    """``Σ_i S_i``, shape ``(B, 1, *spatial)``."""
    momentum: Tensor
    """``Σ_i S_i ξ_i``, shape ``(B, D, *spatial)``."""
    contracted_energy: Tensor
    """``Σ_i S_i |ξ_i|^2``, shape ``(B, 1, *spatial)``."""
    heat_flux: Tensor
    """``Σ_i S_i |ξ_i|^2 ξ_i``, shape ``(B, D, *spatial)`` (JFM third-order channel)."""


def node_velocities(
    lattice: Lattice,
    velocity: Tensor,
    temperature: Tensor,
) -> Tensor:
    """Microvelocities ``ξ_i`` for Li–Shan moment sums."""
    peculiar = lattice.peculiar_velocities(velocity, temperature)
    return peculiar + velocity.unsqueeze(1)


def discrete_population_moments(source: Tensor, xi: Tensor) -> PopulationMoments:
    """
    Contract discrete sources with microvelocity ``ξ``.

    ``source`` is ``(B, Q, *spatial)``; ``xi`` is ``(B, Q, D, *spatial)``.
    """
    if source.ndim < 2 or xi.ndim < 3:
        raise ValueError(
            f"source {tuple(source.shape)} and xi {tuple(xi.shape)} must include Q and D"
        )
    if int(source.shape[0]) != int(xi.shape[0]) or int(source.shape[1]) != int(
        xi.shape[1]
    ):
        raise ValueError("source and xi must share batch and Q dimensions")
    zeroth = source.sum(dim=1, keepdim=True)
    momentum = (source.unsqueeze(2) * xi).sum(dim=1)
    xi_sq = (xi * xi).sum(dim=2, keepdim=True)
    contracted_energy = (source * xi_sq).sum(dim=1, keepdim=True)
    heat_flux = (source.unsqueeze(2) * xi_sq * xi).sum(dim=1)
    return PopulationMoments(
        zeroth=zeroth,
        momentum=momentum,
        contracted_energy=contracted_energy,
        heat_flux=heat_flux,
    )


def max_abs(x: Tensor) -> float:
    return float(x.abs().max().item())


__all__ = [
    "PopulationMoments",
    "node_velocities",
    "discrete_population_moments",
    "max_abs",
]
