# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The Grad reconstruction of wall populations in the lab frame, for any solver.

Given the populations at boundary-adjacent nodes in an active stencil gauge, the module
constrains the wall observables in the lab-frame wall gauge and reconstructs the populations
by a Grad expansion. It transforms them back and preserves the constrained zeroth
moment.

The live layout is ``(B, C, *spatial)`` with the gathered node index as the only spatial
axis: populations ``(B, Q, N)``, velocity ``(B, D, N)`` and scalars ``(B, 1, N)``.

Delivery lives with the solver. It covers the ghost cells of a finite-volume face pass
(``neurde.solver.finite_volume.boundaries.walls``). This file holds the reconstruction,
so that the kinetic layer does not import the solver.

References:
- [@Dorschner2015]: the Grad approximation for moving and stationary walls.
- [@Kallikounis2024]: the moment-invariance Grad transform.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import NamedTuple

import torch

from neurde.kinetic.contracts import NodeFrame
from neurde.kinetic.polynomials.hermite.basis import (
    bulk_velocity_temperature_for_grad_cascade,
    hermite_basis,
    hermite_coeffs_from_raw_moments,
    moment_exponents,
    moments_from_frame,
    tensor_product_hermite_reconstruct,
)
from neurde.lattice.lattice import Lattice
from neurde.utils.tensor import dtype_eps

Tensor = torch.Tensor

# Independent moments for total-order K in D dimensions: C(D+K, K).
# The wall Grad contract reconstructs with the tensor-product Hermite basis, so the set
# must be a product of 1-D rules exact to the cubic Hermite polynomial along each axis
# (``hermite_order >= 3``) and have at least that many channels: order 2 needs
# C(D+2, 2) (D2Q9: 6 of 9, D3Q27: 10 of 27). Grad kernels work with float
# abscissae; LBM obstacle links additionally need integer ones.
GRAD_WALL_ORDER = 2
"""The one wall moment order that the Grad contract supports."""


def grad_wall_order(lattice: Lattice) -> int:
    """
    Return the Grad wall ``max_order`` of a lattice: :data:`GRAD_WALL_ORDER`.

    Args:
        lattice: The velocity set.

    Returns:
        The wall moment order.

    Raises:
        ValueError: If the lattice cannot carry it. It needs a product of 1-D rules
            exact to the cubic Hermite polynomial, with at least ``C(D + 2, 2)``
            channels.
    """
    tensor_product = lattice.hermite_order is not None and lattice.hermite_order >= 3
    if not (tensor_product and lattice.Q >= math.comb(lattice.D + GRAD_WALL_ORDER, 2)):
        raise ValueError(
            f"Grad wall reconstruction is not supported on lattice {lattice.name!r}: "
            "it needs a product of 1-D rules exact to the cubic Hermite polynomial"
        )
    return GRAD_WALL_ORDER


def _momentum_exponent(dim: int, axis: int) -> tuple[int, ...]:
    exp = [0] * dim
    exp[axis] = 1
    return tuple(exp)


def _expand_velocity(u: Tensor, *, batch: int, n: int, dim: int) -> Tensor:
    """Promote ``(D,)`` or ``(B, D, N)`` wall/stencil velocity to ``(B, D, N)``."""
    if u.shape == (dim,):
        return u.view(1, dim, 1).expand(batch, dim, n)
    if u.shape == (batch, dim, n):
        return u
    raise ValueError(
        f"velocity must be (D,) or (B, D, N)=({batch}, {dim}, {n}); "
        f"got {tuple(u.shape)}"
    )


def _require_node_batch_pops(
    populations: Tensor, c_roots: Tensor
) -> tuple[int, int, int]:
    if populations.ndim != 3 or populations.shape[0] < 1:
        raise ValueError(
            "populations must be shaped (B, Q, N); "
            f"got shape {tuple(populations.shape)}"
        )
    batch, q, _ = (
        populations.shape[0],
        populations.shape[1],
        populations.shape[2],
    )
    dim = c_roots.shape[-1]
    if c_roots.shape != (q, dim):
        raise ValueError(
            f"c_roots must be (Q, D)=({q}, {dim}); got {tuple(c_roots.shape)}"
        )
    return batch, q, dim


class WallGauge(NamedTuple):
    """
    What the wall constraint makes of the populations of a node, in the *wall* gauge.

    The populations carry the moments of the node up to the wall order, with the
    momentum replaced by the wall's. They are reconstructed in the gauge
    ``(u_wall, T_gauge)`` and drawn toward the equilibrium of that gauge where they are
    negative.

    Attributes:
        populations: The populations in the wall gauge, of shape ``(B, Q, N)``.
        equilibrium: The equilibrium of the wall gauge at the zeroth moment, of shape
            ``(B, Q, N)``.
        zeroth: The constrained zeroth moment, of shape ``(B, N)``.
        wall_frame: The wall gauge, ``(u_wall, T_gauge)``.
        stencil_frame: The stencil gauge, ``(u_stencil, T_stencil)``.
    """

    populations: Tensor
    equilibrium: Tensor
    zeroth: Tensor
    wall_frame: NodeFrame
    stencil_frame: NodeFrame


def _reflect_raw_moments(
    moments: dict[tuple[int, ...], Tensor],
    exponents: Sequence[tuple[int, ...]],
    center: Tensor,
) -> dict[tuple[int, ...], Tensor]:
    """
    Reflect the raw moments of a population through a velocity.

    The reflection is ``f(v) -> f(2 center - v)``. The moments about ``center`` get a
    factor ``(-1)^n`` for each one of order ``n``, and are then taken back to the
    origin. The exponents must be closed downward, meaning all exponents of a total
    order, which the binomial shift reads. About ``center = 0`` the reflection is the
    sign flip of each moment. About the face of a wall that moves, it is the
    Galilean-exact reflection of the gas at the velocity of the wall.

    Args:
        moments: The raw moment of each exponent, of shape ``(B, N)``.
        exponents: The multi-index exponents of ``moments``.
        center: The velocity to reflect through, of shape ``(B, D, N)``.

    Returns:
        The raw moments of the reflected population.
    """

    def shifted(
        source: dict[tuple[int, ...], Tensor], offset: Tensor
    ) -> dict[tuple[int, ...], Tensor]:
        out = {}
        for exp in exponents:
            total = torch.zeros_like(source[exp])
            for sub in itertools.product(*(range(power + 1) for power in exp)):
                term = source[sub] * math.prod(
                    math.comb(power, part) for power, part in zip(exp, sub)
                )
                for axis, (power, part) in enumerate(zip(exp, sub)):
                    if power != part:
                        term = term * offset[:, axis] ** (power - part)
                total = total + term
            out[exp] = total
        return out

    central = shifted(moments, -center)
    return shifted(
        {exp: value * (-1.0) ** sum(exp) for exp, value in central.items()}, center
    )


def contract_populations_toward_target(
    pops: Tensor,
    target: Tensor,
    *,
    floor: float,
) -> tuple[Tensor, Tensor]:
    """
    Contract populations toward a target just enough to restore positivity.

    The contraction is ``target + theta (pops - target)``. It takes the largest
    ``theta in [0, 1]`` that keeps every channel at or above ``floor``. The floor is the
    positivity floor that the solver or the lattice owns (``Numeric.floor``, see
    [@Kallikounis2024]). The function replaces a non-finite channel
    by the target first.

    Args:
        pops: The populations, of shape ``(B, Q, *spatial)``.
        target: The populations to contract toward, of the same shape.
        floor: The lowest value that a channel may take.

    Returns:
        The repaired populations, and ``theta`` of shape ``(B, *spatial)``.
    """
    safe = torch.where(torch.isfinite(pops), pops, target)
    delta = safe - target
    theta = torch.where(
        delta < 0,
        (target - floor) / (-delta).clamp_min(dtype_eps(delta)),
        torch.ones_like(delta),
    ).amin(dim=1)
    theta = torch.nan_to_num(theta.clamp(0.0, 1.0), nan=0.0, posinf=0.0, neginf=0.0)
    return target + theta.unsqueeze(1) * delta, theta


def _wall_gauge(
    populations: Tensor,
    *,
    lattice: Lattice,
    u_stencil: Tensor,
    T_fluid: Tensor,
    u_wall: Tensor,
    T_wall: Tensor,
    zeroth: Tensor | None,
    max_order: int,
    T_stencil: Tensor | None = None,
    reflection_center: Tensor | None = None,
) -> WallGauge:
    """
    Apply the wall constraint to populations in the stencil gauge.

    The constraint keeps the moments up to ``max_order`` and sets the momentum to the
    wall's. It sets the zeroth moment to ``zeroth``, or to the own zeroth moment of the
    populations when that is ``None``. It reconstructs the populations in the wall gauge
    by the order-``max_order`` Grad expansion.

    Every moment of the node is the one that a reversal of every velocity makes of it.
    The reversal is about the face of the wall, at the mean of the velocity of the
    stencil and of the wall. The odd moments about that velocity change sign, the heat
    flux among them. The change of the zeroth moment carries to all of them. That is the
    cell past a no-slip wall, moving or not.

    Of the second moments only the non-equilibrium part is kept. The equilibrium part is
    the state of the wall, ``zeroth (u_w u_w + T_w delta)``. The populations therefore
    have the temperature of the wall and not that of the fluid. The reversal is about
    ``reflection_center``. By default that is the mean of the velocity of the stencil
    and of the wall. It is right where the stencil is the own frame of the fluid, as a
    finite-volume cell's is. The stencil of a lattice is its fixed shift, so a lattice
    passes the mean of the velocity of the fluid and of the ghost.

    The stencil gauge is the one that the populations are written in. Its nodes are
    ``u_stencil + sqrt(T_stencil) x``, with ``x`` the Gauss-Hermite abscissae. A
    finite-volume cell writes its populations in its own gauge, the fluid's. For it
    ``T_stencil`` is ``None``, and the default is ``T_fluid``. A lattice writes them on
    its fixed nodes, whatever the temperature of the gas. Its gauge has the reference
    temperature of the lattice, and the temperature of the fluid only blends with the
    wall's into the wall gauge. A lattice read at the temperature of the fluid delivers
    a wall velocity ``u_w sqrt(T_lattice / T_fluid)``.

    Args:
        populations: The populations, of shape ``(B, Q, N)``.
        lattice: The velocity set.
        u_stencil: The velocity of the stencil gauge, of shape ``(D,)`` or
            ``(B, D, N)``.
        T_fluid: The temperature of the fluid, of shape ``(B, 1, N)``.
        u_wall: The velocity of the wall, of shape ``(D,)`` or ``(B, D, N)``.
        T_wall: The temperature of the wall gauge, of shape ``(B, 1, N)``.
        zeroth: The constrained zeroth moment, of shape ``(B, 1, N)``, or ``None``.
        max_order: The highest total order of the moments that the constraint keeps.
        T_stencil: The temperature of the stencil gauge, of shape ``(B, 1, N)``.
            ``None`` takes ``T_fluid``.
        reflection_center: The velocity of the reversal, of shape ``(B, D, N)``.
            ``None`` takes the mean of the velocity of the stencil and of the wall.

    Returns:
        The populations and their equilibrium in the wall gauge, with the zeroth moment
        and the two frames.
    """
    c_roots = lattice.grad_abscissae
    TL = c_roots.new_tensor(lattice.reference_temperature)
    floor = lattice.numeric.floor
    batch, _q, dim = _require_node_batch_pops(populations, c_roots)
    n = populations.shape[2]
    w_view = lattice.static_weights.reshape(1, -1, *([1] * (populations.ndim - 2)))
    u_s = _expand_velocity(u_stencil, batch=batch, n=n, dim=dim)
    u_w = _expand_velocity(u_wall, batch=batch, n=n, dim=dim)
    T_f = torch.clamp(T_fluid, min=floor)
    T_s = T_f if T_stencil is None else torch.clamp(T_stencil, min=floor)
    T_gauge = torch.clamp(T_wall, min=floor)

    exponents = moment_exponents(dim, max_order)
    moments = {
        exp: val.clone()
        for exp, val in moments_from_frame(
            populations,
            lattice,
            NodeFrame(velocity=u_s, temperature=T_s),
            exponents,
            grad_abscissae=True,
        ).items()
    }
    center = 0.5 * (u_s + u_w) if reflection_center is None else reflection_center
    moments = _reflect_raw_moments(moments, exponents, center)
    zero = tuple(0 for _ in range(dim))
    zeroth_node = moments[zero]
    if zeroth is None:
        rho = torch.clamp(moments[zero], min=floor)
    else:
        rho = torch.clamp(zeroth[:, 0], min=floor)
        moments[zero] = rho
    for axis in range(dim):
        exp = _momentum_exponent(dim, axis)
        # the reversed first moment, with the zeroth's change: for a ``g``
        # population it carries its non-equilibrium energy flux too
        moments[exp] = moments[exp] * (rho / torch.clamp(zeroth_node, min=floor))
    for exp in exponents:
        if sum(exp) != 2:
            continue
        a, b = [axis for axis, power in enumerate(exp) for _ in range(power)]
        wall_eq = rho * (u_w[:, a] * u_w[:, b] + (T_gauge[:, 0] if a == b else 0.0))
        # the reflected node has the wall's velocity, whatever the fluid's
        node_eq = zeroth_node * (u_w[:, a] * u_w[:, b] + (T_f[:, 0] if a == b else 0.0))
        moments[exp] = moments[exp] + wall_eq - node_eq

    u_w_c, T_w_c = bulk_velocity_temperature_for_grad_cascade(u_w, T_gauge)
    coeffs = hermite_coeffs_from_raw_moments(
        moments,
        u_w_c,
        T_w_c,
        TL,
        exponents,
        max_order=max_order,
        floor=floor,
    )
    bases = hermite_basis(c_roots, TL, max_order)
    pops_wall = w_view * tensor_product_hermite_reconstruct(
        coeffs,
        bases,
        torch.zeros_like(populations),
    )
    eq_wall = rho.unsqueeze(1) * w_view
    pops_wall, _ = contract_populations_toward_target(pops_wall, eq_wall, floor=floor)
    return WallGauge(
        pops_wall,
        eq_wall,
        rho,
        NodeFrame(velocity=u_w, temperature=T_gauge),
        NodeFrame(velocity=u_s, temperature=T_s),
    )


def reconstruct_ghost_populations(
    populations: Tensor,
    *,
    lattice: Lattice,
    u_stencil: Tensor,
    T_fluid: Tensor,
    u_ghost: Tensor,
    T_ghost: Tensor,
    zeroth: Tensor | None = None,
    max_order: int = GRAD_WALL_ORDER,
) -> Tensor:
    """
    Reconstruct the populations of a ghost cell, in the own gauge of the ghost cell.

    The gauge is ``(u_ghost, T_ghost)``. A finite-volume solver holds the populations of
    each cell in the frame of the cell. The delivery of a wall is therefore the
    populations of the cells past it, and not a rewrite of the node at it. They are the
    populations of the node with the momentum replaced by ``zeroth * u_ghost``, the
    state that a reflection about the wall face has. The equilibrium part of the second
    moments is that of the state of the ghost,
    ``zeroth (u_ghost u_ghost + T_ghost delta)``, and the non-equilibrium part is kept,
    up to ``max_order``. The function reconstructs them in the ghost gauge as
    the stencil reconstruction does.

    Args:
        populations: The populations of the node, of shape ``(B, Q, N)``.
        lattice: The velocity set.
        u_stencil: The velocity of the stencil gauge, of shape ``(D,)`` or
            ``(B, D, N)``.
        T_fluid: The temperature of the fluid, of shape ``(B, 1, N)``.
        u_ghost: The velocity of the ghost, of shape ``(B, D, N)``.
        T_ghost: The temperature of the ghost, of shape ``(B, 1, N)``.
        zeroth: The zeroth moment of the ghost, of shape ``(B, 1, N)``. ``None`` takes
            the density of the node, for an ``f`` population. It is the zeroth moment of
            a ``g`` population otherwise.
        max_order: The highest total order of the moments that the reconstruction keeps.

    Returns:
        The ghost populations, of shape ``(B, Q, N)``.
    """
    gauge = _wall_gauge(
        populations,
        lattice=lattice,
        u_stencil=u_stencil,
        T_fluid=T_fluid,
        u_wall=u_ghost,
        T_wall=T_ghost,
        zeroth=zeroth,
        max_order=max_order,
    )
    mass = lattice.numeric.clamp_floor(gauge.populations.sum(dim=1))
    return gauge.populations * (gauge.zeroth / mass).unsqueeze(1)


__all__ = [
    "GRAD_WALL_ORDER",
    "contract_populations_toward_target",
    "grad_wall_order",
    "reconstruct_ghost_populations",
]
