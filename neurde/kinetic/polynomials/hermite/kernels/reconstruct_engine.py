# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The eager kernels of the Grad and Hermite machinery.

The kernels compute the raw moments of a population and reconstruct populations from
Hermite coefficients. The reconstruction works on trailing-Q populations ``(..., Q)``.
The public APIs in :mod:`neurde.kinetic.polynomials.hermite.basis` use the live layout,
and they pack and unpack through :mod:`neurde.utils.layout`. ``basis.py`` calls these
kernels eager or compiled, so they sit below it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from .hermite_sum import hermite_sum

Tensor = torch.Tensor


def moments_field_axes(
    populations: Tensor,
    v: Tensor,
    exponents: Sequence[tuple[int, ...]],
) -> Tensor:
    """
    Compute the raw moments of populations for a list of exponents.

    Args:
        populations: The populations, of shape ``(B, Q, *spatial)``.
        v: The node velocities, of shape ``(B, Q, D, *spatial)``.
        exponents: The multi-index exponents of the moments.

    Returns:
        The moments, of shape ``(B, K, *spatial)``, in the order of ``exponents``.
    """
    columns = []
    for exponent in exponents:
        term = populations
        for axis, power in enumerate(exponent):
            if power:
                term = term * v[:, :, axis] ** power
        columns.append(term.sum(dim=1))
    return torch.stack(columns, dim=1)


def hermite_design_matrix(
    bases: Sequence[Sequence[Tensor]],
    exponent_order: Sequence[tuple[int, ...]],
) -> Tensor:
    """
    Build the matrix of the tensor-product Hermite functions on the nodes.

    Row ``k`` is the tensor-product Hermite function of ``exponent_order[k]`` on the
    nodes that the per-axis ``bases`` were evaluated at.

    Args:
        bases: The Hermite basis of each axis, as ``hermite_basis`` returns it.
        exponent_order: The multi-index exponent of each row.

    Returns:
        The matrix, of shape ``(K, Q)``.
    """
    columns = []
    for exponent in exponent_order:
        col = bases[0][exponent[0]]
        for axis in range(1, len(exponent)):
            col = col * bases[axis][exponent[axis]]
        columns.append(col)
    return torch.stack(columns, dim=0)


def tensor_product_hermite_reconstruct_trailing_q(
    coeffs_or_stack: Mapping[tuple[int, ...], Tensor] | Tensor,
    bases: Sequence[Sequence[Tensor]],
    out: Tensor,
    *,
    exponent_order: Sequence[tuple[int, ...]],
    design: Tensor | None = None,
) -> Tensor:
    """
    Reconstruct trailing-Q populations from Hermite coefficients.

    The function accepts a coefficient dict (eager) or a stacked ``(..., K)`` tensor
    (compiled). It adds the reconstruction to ``out``.

    Args:
        coeffs_or_stack: The coefficients, as a dict by exponent or as a stacked tensor.
        bases: The Hermite basis of each axis.
        out: The populations to add to, of shape ``(..., Q)``.
        exponent_order: The multi-index exponent of each coefficient, in stack order.
        design: The matrix from :func:`hermite_design_matrix` of ``bases``, when the
            caller holds it already. It depends on the nodes only, so one build serves a
            lattice.

    Returns:
        The populations, of shape ``(..., Q)``.
    """
    if isinstance(coeffs_or_stack, Tensor):
        coeff_stack = coeffs_or_stack
    else:
        coeff_stack = torch.stack(
            [coeffs_or_stack[exponent] for exponent in exponent_order],
            dim=-1,
        )
    if design is None:
        design = hermite_design_matrix(bases, exponent_order)
    return out + hermite_sum(coeff_stack, design)
