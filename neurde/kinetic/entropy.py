# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The Boltzmann H of populations, and the channel sums that compute it.

``H = sum_q f_q (ln f_q - ln w_q)`` is the entropy that the entropic stabilizers, the
entropy calculators and the thermodynamic metrics read. The root of ``H`` along a
segment of populations, the ELBM path length, is in
:mod:`neurde.solver.lbm.collisions.entropic.numeric.entropy_root`.

The LBM entropic collisions, ``neurde.calculators`` and ``neurde.evaluation`` import this
file. It sits in ``neurde.kinetic`` so that none of them imports a solver to read ``H``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch

from neurde.utils.compile import compile_enabled
from neurde.utils.tensor import dtype_tiny

if TYPE_CHECKING:
    from neurde.lattice import Lattice


def broadcast_weights(
    lattice_weights: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    """
    Shape the lattice weights to broadcast over ``(B, Q, *spatial)``.

    Args:
        lattice_weights: The weights of the nodes. A one-dimensional tensor has shape
            ``(Q,)``. Any other shape is returned as it is.
        like: A population tensor ``(B, Q, *spatial)``. Only its rank is read.

    Returns:
        The weights as shape ``(1, Q, 1, ...)`` for a one-dimensional input.
    """
    if lattice_weights.ndim == 1:
        return lattice_weights.view(
            1, lattice_weights.numel(), *([1] * (like.ndim - 2))
        )
    return lattice_weights


def population_channels(
    *populations: torch.Tensor,
) -> Iterator[tuple[torch.Tensor, ...]]:
    """
    Yield the populations in the pieces that a sum over ``Q`` reads.

    Each piece holds ``(B, Q, *spatial)`` tensors, or ``(1, Q, 1, ...)`` weight tables.
    The caller sums the per-cell terms of the pieces.

    The function yields the whole of them as one piece in two cases. The first is a
    fused sum under compile. The kernel then keeps no ``Q``-channel temporary, and a
    per-channel body makes the graph of a Newton chunk far larger and slower. The second
    is a graph being recorded. It saves the same tensors either way, and the per-channel
    launches cost more.

    Otherwise the function yields one channel at a time, so that no ``Q``-channel
    temporary is alive at once. On a large brick of ``D3Q27`` that is over an order of
    magnitude less memory.

    Args:
        *populations: Tensors with the node axis at position 1. All have the same ``Q``.

    Yields:
        A tuple with one slice of each tensor in ``populations``.
    """
    graph = torch.is_grad_enabled() and any(p.requires_grad for p in populations)
    if compile_enabled() or graph:
        yield populations
        return
    for q in range(populations[0].shape[1]):
        yield tuple(p[:, q : q + 1] for p in populations)


def entropy_h(F: torch.Tensor, lattice_weights: torch.Tensor) -> torch.Tensor:
    """
    Compute the Boltzmann H ``sum_q F_q (log F_q - log w_q)`` of populations.

    The function clamps ``F`` at the tiny value of its dtype and replaces a non-finite
    sum by zero.

    Args:
        F: The populations, of shape ``(B, Q, *spatial)``.
        lattice_weights: The weights ``w_q`` of the nodes.

    Returns:
        H, of shape ``(B, 1, *spatial)``.
    """
    weights = broadcast_weights(lattice_weights, F)
    F_safe = torch.clamp(F, min=dtype_tiny(F))
    H_val = torch.zeros_like(F_safe[:, :1])
    for f_c, w_c in population_channels(F_safe, weights):
        log_ratio = torch.log(f_c) - torch.log(w_c)
        H_val = H_val + torch.sum(f_c * log_ratio, dim=1, keepdim=True)
    return torch.nan_to_num(H_val, nan=0.0, posinf=0.0, neginf=0.0)


def boltzmann_h(
    F: torch.Tensor, lattice: Lattice, temperature: torch.Tensor
) -> torch.Tensor:
    """
    Compute the Boltzmann H of populations on a lattice at the flow temperature.

    The function calls :func:`entropy_h` with the weights that the lattice has at that
    temperature, in the dtype and on the device of ``F``.

    Args:
        F: The populations, of shape ``(B, Q, *spatial)``.
        lattice: The lattice that the populations live on.
        temperature: The flow temperature, which sets the weights of the lattice.

    Returns:
        H, of shape ``(B, 1, *spatial)``.
    """
    weights = lattice.weights(temperature).to(device=F.device, dtype=F.dtype)
    return entropy_h(F, weights)
