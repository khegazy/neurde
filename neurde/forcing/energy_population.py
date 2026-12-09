# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Spread an energy-density rate over the energy population of a lattice.

The lattice step and the finite-volume step both deliver an energy source on their energy
population as ``alpha w_i S``. They differ in the factor and in the weights. The energy
population ``G`` of the lattice solver carries ``2 rho E``, so its factor is 2 and its
weights follow the temperature. The energy population ``gt`` of the finite-volume solver carries
``rho E``, so its factor is 1 and its weights are static. This file holds the one
formula, so that the shape check and the broadcast of the weights exist once.
"""

from __future__ import annotations

from torch import Tensor


def energy_population_source(
    energy_source_density: Tensor, weights: Tensor, *, alpha: float
) -> Tensor:
    """
    Return the energy population source ``alpha w_i S`` of an energy-density rate.

    The sum over the lattice directions is ``alpha S`` when the weights sum to one.

    Args:
        energy_source_density: The energy-density rate ``S``, shape ``(B, 1, *spatial)``.
        weights: The weights ``w_i``. A shape ``(Q,)`` holds one set for all cells and a
            shape ``(B, Q)`` one set for each batch entry. Any other shape must
            broadcast against the result.
        alpha: The factor of the zeroth moment. It is 2 for the lattice solver and 1
            for the finite-volume solver.

    Returns:
        The source, shape ``(B, Q, *spatial)``.

    Raises:
        ValueError: If ``energy_source_density`` does not have shape ``(B, 1, *spatial)``.
    """
    source = energy_source_density
    if source.ndim < 2 or source.shape[1] != 1:
        raise ValueError(
            f"energy_source_density must be (B, 1, *spatial); got {tuple(source.shape)}"
        )
    weights = weights.to(device=source.device, dtype=source.dtype)
    spatial_ones = [1] * (source.ndim - 2)
    if weights.ndim == 1:
        weights = weights.view(1, -1, *spatial_ones)
    elif weights.ndim == 2:
        weights = weights.view(source.shape[0], -1, *spatial_ones)
    return alpha * weights * source
