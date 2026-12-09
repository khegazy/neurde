# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The Grad projection of populations from their raw moments.

A population on the nodes of a lattice is rebuilt from the raw moments that its Grad
contract preserves, as a Hermite expansion of order 3 for ``f`` and order 2 for ``g``.
The rebuilt population carries those moments exactly. The finite-volume frame map, the
Grad equilibrium and the ghost walls import this file. The pieces that it composes are
in ``basis.py``.

Algorithm [@Kallikounis2022, Sec. II C and Eqs. 16-22]:

1. Compute the raw moments M_k of the populations [@Kallikounis2022, Eq. 17]. For f the
   moments are k = 0..3. For g they are k = 0..2.
2. Express the populations as a Grad / Hermite projection of order 3 for f and order 2
   for g [@Kallikounis2022, Eq. 16]. Equations 19-22 of the same paper solve in closed
   form for the unknown coefficients ``a_0, a_1, a_2, a_3``.

In 2D the same idea is applied on the product lattice D2Q16. The sweep goes first in y,
where it solves 1D systems at fixed m, and then in x. This exploits the tensor-product
structure of the D1Q4 x D1Q4 quadrature. It avoids forming the full 10x10 inverse matrix
that [@Kallikounis2022, Eq. 25] writes generically.

Population conventions:

* f populations: preserved through 3rd order  (10 coefficients in 2D)
* g populations: preserved through 2nd order  (6 coefficients in 2D)

Mapping to the paper:

* [@Kallikounis2022, Eq. 16]: third-order Grad projection.
* [@Kallikounis2022, Eq. 17]: moment tensor M_k.
* [@Kallikounis2022, Eqs. 19-22]: closed-form Hermite coefficients a_0..a_3 in terms of
  (M_k, u, T).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from neurde.kinetic.contracts import GradPopulationContract, NodeFrame
from neurde.kinetic.polynomials.hermite.basis import (
    bulk_velocity_temperature_for_grad_cascade,
    grad_tables,
    hermite_coeffs_from_raw_moments,
    moment_exponents,
    moments_from_frame,
    tensor_product_hermite_reconstruct,
)
from neurde.lattice.lattice import Lattice
from neurde.utils.layout import validate_velocity_field_axes

Tensor = torch.Tensor


def contract_exponents(
    velocity_dim: int,
    grad_contract: GradPopulationContract,
    *,
    max_order: int | None = None,
) -> tuple[tuple[tuple[int, ...], ...], int]:
    """
    Return the raw-moment exponents that a Grad contract preserves, and their order.

    The total order is 3 for ``f`` and 2 for ``g``.

    Args:
        velocity_dim: The number of velocity components ``D``.
        grad_contract: The Grad contract of the population.
        max_order: An order that replaces the order of the contract.

    Returns:
        The multi-index exponents up to the order, and the order.

    Raises:
        ValueError: If ``max_order`` is negative.
    """
    if max_order is None:
        max_order = grad_contract.order
    elif max_order < 0:
        raise ValueError("max_order must be non-negative.")
    return (
        moment_exponents(velocity_dim, max_order),
        max_order,
    )


def populations_from_raw_moments(
    moments: dict[tuple[int, ...], Tensor],
    lattice: Lattice,
    dst: NodeFrame,
    *,
    exponents: Sequence[tuple[int, ...]],
    max_order: int,
    like: Tensor,
    grad_abscissae: bool = False,
) -> Tensor:
    """
    Build the populations in a destination frame from their raw moments.

    The Hermite coefficients are those of [@Kallikounis2022, Eqs. 19-22] and the
    expansion is that of [@Kallikounis2022, Eq. 16]. A Grad expansion on a Gauss-Hermite
    set carries the moments that it was built from exactly. The moments of the result
    through ``max_order`` are therefore ``moments``.

    Args:
        moments: The raw moment of each exponent in ``exponents`` (see
            :func:`contract_exponents`), of shape ``(B, *spatial)``.
        lattice: The velocity set of the nodes.
        dst: The destination frame.
        exponents: The multi-index exponents of ``moments``.
        max_order: The highest total order of the expansion.
        like: A tensor of shape ``(B, Q, *spatial)`` with the layout, dtype and device
            of the populations to return.
        grad_abscissae: Whether the nodes come from the Grad abscissae of the lattice.

    Returns:
        The populations on the nodes of ``lattice``, of shape ``(B, Q, *spatial)``.
    """
    tables = grad_tables(lattice, grad_abscissae=grad_abscissae, dtype=like.dtype)
    w, TL = tables.w, tables.TL
    floor = lattice.numeric.floor
    u_dst_c, T_dst_c = bulk_velocity_temperature_for_grad_cascade(
        dst.velocity,
        dst.temperature,
    )

    coeffs = hermite_coeffs_from_raw_moments(
        moments,
        u_dst_c,
        T_dst_c,
        TL,
        exponents,
        max_order=max_order,
        floor=floor,
    )
    val = tensor_product_hermite_reconstruct(
        coeffs,
        tables.bases(max_order),
        torch.zeros_like(like),
        design=tables.design(max_order, tuple(coeffs)),
    )
    w_view = w.reshape(1, -1, *([1] * (like.ndim - 2)))
    return w_view * val


def raw_moments(
    populations: Tensor,
    lattice: Lattice,
    src: NodeFrame,
    *,
    grad_contract: GradPopulationContract,
    grad_abscissae: bool = False,
    max_order: int | None = None,
) -> dict[tuple[int, ...], Tensor]:
    """
    Compute the raw moments that the populations carry in their frame.

    These are the moments that the Grad contract preserves. They belong to the
    populations and their own frame.

    Args:
        populations: The populations, of shape ``(B, Q, *spatial)``.
        lattice: The velocity set.
        src: The frame that the populations live in.
        grad_contract: The Grad contract, which picks the exponents.
        grad_abscissae: Whether the nodes come from the Grad abscissae of the lattice.
        max_order: An order that replaces the order of the contract.

    Returns:
        The moment of each exponent, of shape ``(B, *spatial)``.
    """
    velocity_dim = lattice.velocities.shape[-1]
    validate_velocity_field_axes(src.velocity, velocity_dim=velocity_dim)
    exponents, _ = contract_exponents(velocity_dim, grad_contract, max_order=max_order)
    return moments_from_frame(
        populations, lattice, src, exponents, grad_abscissae=grad_abscissae
    )
