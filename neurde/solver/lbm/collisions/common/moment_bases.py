# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the moment bases of the multiple-relaxation-time collision.

The MRT collision (``mrt/modal.py``) and KBC import the bases. They sit in ``common/``
because neither family owns them, and a basis has no dependence on a collision.

A basis takes the populations of a cell to moments. It splits the moments into the
*hydrodynamic* ones and the *ghost* ones. The hydrodynamic modes are the conserved
quantities, the stress and what the energy of a thermal population carries. They are every
mode of Hermite order at most 2. The ghost modes are the rest. The hydrodynamic modes set
the transport coefficients, so they relax at the rate that the physics asks for. The ghost
modes carry no physics at the order of the lattice. A collision can damp them faster.

* :class:`ProductHermite`: the tensor-product probabilists' Hermite polynomials of the
  abscissae, for any product velocity set [@Shan2006]. In the frame of the
  lattice, with the ghost modes at rate 1, this is the regularized collision [@Latt2006]. The collision can also take the modes *central*. They are then about
  the velocity of the populations, relative to the shift of the lattice. The relaxation
  is then Galilean invariant. With the ghost modes at rate 1, this is the recursive
  regularized collision [@Malaspinas2015; @Hosseini2019b, Eqs. 31-32].
* :func:`lallemand_luo`: the D2Q9 moments of [@Lallemand2000], in the frame at rest. They are orthogonal under the unweighted inner product.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import torch

from neurde.kinetic.polynomials.hermite.basis import hermite_polynomials
from neurde.lattice.lattice import Lattice

HYDRODYNAMIC_ORDER = 2
"""
The Hermite order up to which a mode is hydrodynamic.

The modes are mass, momentum and stress, and the heat flux of an energy population.
"""

LALLEMAND_LUO_MODES = ("rho", "e", "eps", "jx", "qx", "jy", "qy", "pxx", "pxy")
LALLEMAND_LUO_HYDRODYNAMIC = ("rho", "e", "jx", "jy", "pxx", "pxy")


@dataclass(frozen=True)
class MomentBasis:
    """
    The moments ``m = forward @ f`` and the populations ``f = inverse @ m`` of a cell.

    The basis names the modes and splits them into hydrodynamic and ghost.

    Args:
        forward: The matrix from populations to moments, shape ``(Q, Q)``.
        inverse: The matrix from moments to populations, shape ``(Q, Q)``.
        names: The name of each mode, in the order of the rows of *forward*.
        ghost: The rows of *forward* that are ghost modes.
    """

    forward: torch.Tensor
    inverse: torch.Tensor
    names: tuple[str, ...]
    ghost: tuple[int, ...]


def lallemand_luo(lattice: Lattice) -> MomentBasis:
    """
    Build the nine D2Q9 moments of [@Lallemand2000, Eq. A1].

    The function computes them once in float64. The caller casts them to the precision of
    the run.

    Args:
        lattice: The velocity set. It must be the unshifted D2Q9.

    Returns:
        The basis. The ghost modes are ``eps``, ``qx`` and ``qy``.

    Raises:
        ValueError: If *lattice* is not the unshifted D2Q9.
    """
    if lattice.name != "D2Q9" or lattice.is_shifted:
        raise ValueError(
            f"The orthogonal basis is for the unshifted D2Q9; got {lattice.name}"
            f"{' shifted' if lattice.is_shifted else ''}."
        )
    nodes = torch.tensor(lattice.spec.nodes, dtype=torch.float64)
    cx, cy = nodes[:, 0], nodes[:, 1]
    q = cx**2 + cy**2
    forward = torch.stack(
        [
            torch.ones_like(q),
            -4.0 + 3.0 * q,
            4.0 - 10.5 * q + 4.5 * q**2,
            cx,
            (-5.0 + 3.0 * q) * cx,
            cy,
            (-5.0 + 3.0 * q) * cy,
            cx**2 - cy**2,
            cx * cy,
        ]
    )
    return MomentBasis(
        forward=forward,
        inverse=torch.linalg.inv(forward),
        names=LALLEMAND_LUO_MODES,
        ghost=tuple(
            i
            for i, name in enumerate(LALLEMAND_LUO_MODES)
            if name not in LALLEMAND_LUO_HYDRODYNAMIC
        ),
    )


@dataclass(frozen=True)
class ProductHermite(MomentBasis):
    """
    The Hermite moments of a product velocity set, in the order of the lattice's links.

    The set has ``n`` nodes along each of ``D`` axes, so ``Q = n ** D``. The mode
    ``(k_1, ..., k_D)`` is ``He_{k_1}(x_1) ... He_{k_D}(x_D)`` with ``x = c / sqrt(theta)``.
    Here ``theta`` is the reference temperature of the lattice. The modes are in
    lexicographic order, so the ``Q`` of them reshape to ``(n, ..., n)``.

    Args:
        forward: The matrix from populations to moments, shape ``(Q, Q)``.
        inverse: The matrix from moments to populations, shape ``(Q, Q)``.
        names: The name of each mode, in the order of the rows of *forward*.
        ghost: The rows of *forward* that are ghost modes.
        D: The number of spatial dimensions.
        n: The number of nodes along each axis.
        nodes: The abscissae of the lattice before its shift, shape ``(Q, D)``.
        inverse_root_temperature: The value ``1 / sqrt(theta)``.
        orders: The Hermite order of each mode, the sum of its ``k_d``.
    """

    D: int
    n: int
    nodes: torch.Tensor
    inverse_root_temperature: float
    orders: tuple[int, ...]


def product_hermite(lattice: Lattice) -> ProductHermite:
    """
    Build the Hermite moments of *lattice*, computed once in float64.

    Args:
        lattice: The velocity set. It must be a product of the same one-dimensional node
            set on every axis.

    Returns:
        The basis. Its ghost modes are those of Hermite order above 2.

    Raises:
        ValueError: If the nodes of *lattice* are not a product of one-dimensional node
            sets, or the node set differs between axes.
    """
    spec = lattice.spec
    n = round(spec.Q ** (1.0 / spec.D))
    nodes = torch.tensor(spec.nodes, dtype=torch.float64)
    axis_nodes = [torch.unique(nodes[:, d]) for d in range(spec.D)]
    if n**spec.D != spec.Q or any(len(a) != n for a in axis_nodes):
        raise ValueError(f"{lattice.name} is not a product of 1-D node sets.")
    if any(not torch.allclose(a, axis_nodes[0]) for a in axis_nodes):
        raise ValueError(f"{lattice.name} has a different node set on each axis.")
    ranks = torch.stack(
        [
            torch.searchsorted(axis_nodes[d], nodes[:, d].contiguous())
            for d in range(spec.D)
        ],
        dim=1,
    )
    position = (ranks * n ** torch.arange(spec.D - 1, -1, -1)).sum(dim=1)
    if sorted(position.tolist()) != list(range(spec.Q)):
        raise ValueError(f"{lattice.name} is not a product of 1-D node sets.")

    root = spec.reference_temperature**0.5
    one_axis = torch.stack(hermite_polynomials(axis_nodes[0] / root, n - 1))
    one_axis_inverse = torch.linalg.inv(one_axis)
    in_product_order = one_axis
    inverse_in_product_order = one_axis_inverse
    for _ in range(spec.D - 1):
        in_product_order = torch.kron(in_product_order, one_axis)
        inverse_in_product_order = torch.kron(
            inverse_in_product_order, one_axis_inverse
        )
    exponents = list(itertools.product(range(n), repeat=spec.D))
    return ProductHermite(
        forward=in_product_order[:, position],
        inverse=inverse_in_product_order[position, :],
        names=tuple("hermite_" + "_".join(map(str, e)) for e in exponents),
        ghost=tuple(i for i, e in enumerate(exponents) if sum(e) > HYDRODYNAMIC_ORDER),
        D=spec.D,
        n=n,
        nodes=nodes,
        inverse_root_temperature=1.0 / root,
        orders=tuple(sum(e) for e in exponents),
    )


def shift_along_axis(x: torch.Tensor, a: torch.Tensor, axis: int) -> torch.Tensor:
    """
    Shift the Hermite coefficients of a function to those about a shifted origin.

    The coefficients *x* are ``n`` of them along *axis*. The shifted coefficients are
    ``y_k = sum_{j <= k} C(k, j) (-a)^(k-j) x_j``. They follow from
    ``He_k(t - a) = sum_j C(k, j) (-a)^(k-j) He_j(t)``, because the Hermite polynomials
    are an Appell sequence. Shifting by ``-a`` undoes the shift.

    Args:
        x: The Hermite coefficients, shape ``(B, n, ..., n, *spatial)``.
        a: The shift of the origin, one per cell, shape ``(B, *spatial)``.
        axis: The axis of *x* along which the ``n`` coefficients lie.

    Returns:
        The shifted coefficients, same shape as *x*.
    """
    columns = x.unbind(axis)
    cells = a.reshape(a.shape[0], *([1] * (x.ndim - 1 - a.ndim)), *a.shape[1:])
    powers = [torch.ones_like(cells)]
    for _ in range(len(columns) - 1):
        powers.append(powers[-1] * -cells)
    return torch.stack(
        [
            columns[k]
            + sum(
                (math.comb(k, j) * powers[k - j] * columns[j] for j in range(k)),
                start=torch.zeros_like(columns[k]),
            )
            for k in range(len(columns))
        ],
        dim=axis,
    )
