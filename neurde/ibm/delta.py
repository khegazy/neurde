# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The regularized delta kernels of the continuum IBM.

Each kernel is a separable product ``δ(x) = ∏_d φ(r_d)`` in lattice units with
``Δx = 1``. All kernels share one interpolate and spread stencil.

``forcing``, ``mls``, ``weights``, ``dd``, ``ghost_neumann`` and ``manager`` import the
kernels, and the ``ibm.delta`` option of an obstacle names one of them. The file is
separate because a kernel is a pure function of the offset. It needs nothing else from
``neurde.ibm``.

The registered kernels are:

- ``peskin_4``: the classic four-point Peskin kernel [@Peskin2002].
- ``peskin_3``: the three-point Peskin kernel in the Roma form [@Peskin2002].
- ``peskin_6``: the six-point Bao-Kaye-Peskin kernel [@Bao2016].
- ``cosine_1_5``: the cosine kernel with support 1.5, from the family of
  [@Lerogeron2025, Eq. 29]. Its amplitude is ``1/3``, which gives a unit partition.
- ``yang_peskin_3``, ``yang_peskin_4`` and ``yang_cosine``: the smoothed parents of
  [@Yang2009]. They address the force chatter of moving boundaries.

Each kernel stores the Peskin constant ``C_s = Σ_j φ(r−j)²``, which does not depend on
``r`` here. The accelerated direct forcing uses ``ω = 1/C_s``
[@Gsell2021; @Suzuki2025].

The Yang variants apply [@Yang2009, Eq. 13]::

    φ̄(r) = ∫_{r−1/2}^{r+1/2} φ(r′) dr′

The smoothing raises the continuity by one derivative. Then ``φ̄′`` satisfies an extra
discrete moment condition. This is the portable fix for the force chatter of moving
boundaries [@Huang2019].

References:
- [@Peskin2002]: the four-point and three-point Peskin kernels (Sec. 6).
- [@Bao2016]: the six-point kernel.
- [@Yang2009]: the smoothing of Eq. 13 and the smoothed parents.
- [@Huang2019]: the review of the force chatter of moving boundaries.
- [@Gsell2019; @Gsell2021]: the force error factor ``≡ ω``.
- [@Suzuki2025]: the accelerated multi-direct-forcing with the optimal ``ω = 1/C_s``.
- [@Lerogeron2025]: the cosine kernel (amplitude note in ``cosine_phi_1_5``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class DeltaKernel:
    """
    A one-dimensional regularized delta kernel ``φ`` with its stencil data.

    Args:
        name: The registered name, as the ``ibm.delta`` option spells it.
        support: The kernel is nonzero for ``|r| < support``, in lattice units.
        stencil_width: The number of integer nodes per axis that cover the support.
        phi: The function that evaluates ``φ(r)`` for an offset tensor ``r`` of any
            shape.
        C_s: The Peskin identity ``Σ_j φ(r − j)²``. It does not depend on ``r`` for the
            registered kernels. The optimal single-shot acceleration is ``ω = 1/C_s``
            ([@Gsell2021; @Suzuki2025]: accelerated
            multi-direct-forcing).
    """

    name: str
    support: float
    stencil_width: int
    phi: Callable[[Tensor], Tensor]
    C_s: float

    @property
    def omega_opt(self) -> float:
        """The Richardson acceleration ``1/C_s`` of the accelerated direct forcing."""
        return 1.0 / self.C_s


def peskin_phi_3(r: Tensor) -> Tensor:
    """
    Evaluate the three-point Peskin kernel ``φ(r)`` with support ``|r| < 1.5``.

    The form is the Roma form of [@Peskin2002, Sec. 6]::

        φ(r) = (1/3)(1 + √(1 − 3 r²))                         |r| ≤ 1/2
             = (1/6)(5 − 3|r| − √(1 − 3(1−|r|)²))             1/2 ≤ |r| ≤ 3/2
             = 0                                               otherwise

    The kernel satisfies the discrete partition of unity and the first-moment condition.

    Args:
        r: The offsets from a marker to the nodes, in lattice units. Any shape.

    Returns:
        The kernel values, the same shape as ``r``.
    """
    a = torch.abs(r)
    out = torch.zeros_like(a)
    m1 = a <= 0.5
    if torch.any(m1):
        ar = a[m1]
        out[m1] = (1.0 / 3.0) * (
            1.0 + torch.sqrt(torch.clamp(1.0 - 3.0 * ar * ar, min=0.0))
        )
    m2 = (a > 0.5) & (a < 1.5)
    if torch.any(m2):
        ar = a[m2]
        omr = 1.0 - ar
        out[m2] = (1.0 / 6.0) * (
            5.0 - 3.0 * ar - torch.sqrt(torch.clamp(1.0 - 3.0 * omr * omr, min=0.0))
        )
    return out


def peskin_phi_4(r: Tensor) -> Tensor:
    """
    Evaluate the four-point Peskin kernel ``φ(r)`` with support ``|r| < 2``.

    The kernel is that of Peskin (*Acta Numerica* 11, 2002). It interpolates linear
    functions exactly and smooth fields to second order.

    Args:
        r: The offsets from a marker to the nodes, in lattice units. Any shape.

    Returns:
        The kernel values, the same shape as ``r``.
    """
    a = torch.abs(r)
    out = torch.zeros_like(a)
    m1 = a <= 1.0
    if torch.any(m1):
        ar = a[m1]
        out[m1] = (
            3.0
            - 2.0 * ar
            + torch.sqrt(torch.clamp(1.0 + 4.0 * ar - 4.0 * ar * ar, min=0.0))
        ) / 8.0
    m2 = (a > 1.0) & (a < 2.0)
    if torch.any(m2):
        ar = a[m2]
        out[m2] = (
            5.0
            - 2.0 * ar
            - torch.sqrt(torch.clamp(-7.0 + 12.0 * ar - 4.0 * ar * ar, min=0.0))
        ) / 8.0
    return out


# The six-point constant [@Bao2016]: K = 59/60 − √29 / 20.
_PESKIN6_K = 59.0 / 60.0 - (29.0**0.5) / 20.0


def peskin_phi_6(r: Tensor) -> Tensor:
    """
    Evaluate the six-point Peskin-like kernel ``φ(r)`` with support ``|r| < 3``.

    The kernel is that of [@Bao2016]. For a special constant ``K`` it satisfies the moment
    conditions through second order and the even–odd condition. It is three times
    differentiable and has strong translational invariance.

    The code follows the reference formula with lattice ``Δx = 1``. UAMMD implements the
    same formula as ``IBM_kernels::GaussianFlexible::sixPoint``. The evaluation runs in
    float64.

    Args:
        r: The offsets from a marker to the nodes, in lattice units. Any shape.

    Returns:
        The kernel values, the same shape and dtype as ``r``.
    """
    a = torch.abs(r.to(dtype=torch.float64)).clamp(max=3.0)
    out = torch.zeros_like(a)
    # R ∈ [0, 1]: fractional part relative to ceil(a)
    R = a - torch.ceil(a) + 1.0
    R2 = R * R
    R3 = R2 * R
    K = _PESKIN6_K
    alpha = 28.0
    beta = 9.0 / 4.0 - 1.5 * (K + R2) + (22.0 / 3.0 - 7.0 * K) * R - (7.0 / 3.0) * R3
    gamma = 0.25 * (
        0.5 * (161.0 / 36.0 - 59.0 / 6.0 * K + 5.0 * K * K) * R2
        + (1.0 / 3.0) * (-109.0 / 24.0 + 5.0 * K) * (R2 * R2)
        + (5.0 / 18.0) * (R3 * R3)
    )
    discr = torch.clamp(beta * beta - 4.0 * alpha * gamma, min=0.0)
    sgn = 1.0 if (1.5 - K) > 0.0 else -1.0
    prefactor = (1.0 / (2.0 * alpha)) * (-beta + sgn * torch.sqrt(discr))

    # Branch on |r| (a). At a == 0 use the r≤0 formula (same as UAMMD).
    m0 = a <= 0.0
    m1 = (a > 0.0) & (a <= 1.0)
    m2 = (a > 1.0) & (a <= 2.0)
    m3 = (a > 2.0) & (a < 3.0)

    if torch.any(m0):
        rp1 = a[m0] + 1.0
        out[m0] = (
            2.0 * prefactor[m0]
            + 0.25
            + (1.0 / 6.0) * (4.0 - 3.0 * K) * rp1
            - (1.0 / 6.0) * rp1 * rp1 * rp1
        )
    if torch.any(m1):
        ar = a[m1]
        out[m1] = 2.0 * prefactor[m1] + 5.0 / 8.0 - 0.25 * (K + ar * ar)
    if torch.any(m2):
        rm1 = a[m2] - 1.0
        out[m2] = (
            -3.0 * prefactor[m2]
            + 0.25
            - (1.0 / 6.0) * (4.0 - 3.0 * K) * rm1
            + (1.0 / 6.0) * rm1 * rm1 * rm1
        )
    if torch.any(m3):
        rm2 = a[m3] - 2.0
        out[m3] = (
            prefactor[m3]
            - 1.0 / 16.0
            + (1.0 / 8.0) * (K + rm2 * rm2)
            - (1.0 / 12.0) * (3.0 * K - 1.0) * rm2
            - (1.0 / 12.0) * rm2 * rm2 * rm2
        )
    return out.to(dtype=r.dtype)


def cosine_phi_1_5(r: Tensor) -> Tensor:
    """
    Evaluate the three-point cosine kernel with support ``|r| < 1.5``.

    The lattice unit-partition form is::

        φ(r) = (1/3) (1 + cos(2 π r / 3))   for |r| < 1.5

    The paper [@Lerogeron2025, Eq. 29] prints the prefactor as ``1/(2r)``, which
    diverges at ``r = 0``. It reads as ``1/(2 · 1.5)`` with the support radius for
    ``r``, so the formula is this kernel with the amplitude ``1/3``. The amplitude gives
    ``Σ_i φ(x-i) = 1`` on the integer lattice, which the constant-field interpolate and
    the noslip condition need. The kernel differs from
    :func:`peskin_phi_3`, which has a piecewise √ formula.

    Args:
        r: The offsets from a marker to the nodes, in lattice units. Any shape.

    Returns:
        The kernel values, the same shape as ``r``.
    """
    a = torch.abs(r)
    out = torch.zeros_like(a)
    m = a < 1.5
    if torch.any(m):
        ar = a[m]
        out[m] = (1.0 / 3.0) * (1.0 + torch.cos(2.0 * torch.pi * ar / 3.0))
    return out


# 8-point Gauss–Legendre nodes/weights on [-1, 1] for Yang smoothing (13).
_GL8_XI = (
    -0.9602898564975363,
    -0.7966664774136267,
    -0.5255324099163290,
    -0.1834346424956498,
    0.1834346424956498,
    0.5255324099163290,
    0.7966664774136267,
    0.9602898564975363,
)
_GL8_W = (
    0.1012285362903763,
    0.2223810344533745,
    0.3137066458778873,
    0.3626837833783620,
    0.3626837833783620,
    0.3137066458778873,
    0.2223810344533745,
    0.1012285362903763,
)


def yang_smooth_from_parent(
    parent_phi: Callable[[Tensor], Tensor], r: Tensor
) -> Tensor:
    """
    Evaluate the Yang smoothing of a parent delta kernel.

    The smoothing ``φ̄(r) = ∫_{r−1/2}^{r+1/2} φ(r′) dr′`` is [@Yang2009, Eq. 13].
    Eight-point Gauss–Legendre quadrature gives the integral. The quadrature is
    exact for smooth parents on each piece and accurate for the √ kernels of Peskin.

    Args:
        parent_phi: The parent kernel. It maps offsets to ``φ`` values.
        r: The offsets from a marker to the nodes, in lattice units. Any shape.

    Returns:
        The smoothed kernel values, the same shape as ``r``.
    """
    # Map ξ∈[-1,1] → r′ = r + ½ ξ,  dr′ = ½ dξ.
    out = torch.zeros_like(r)
    half = r.new_tensor(0.5)
    for xi, wi in zip(_GL8_XI, _GL8_W, strict=True):
        out = out + float(wi) * parent_phi(r + half * xi)
    return half * out


def yang_cosine_phi(r: Tensor) -> Tensor:
    """
    Evaluate the Yang-smoothed four-point cosine kernel with support ``|r| < 2.5``.

    The parent is the cosine kernel of Peskin, ``φ₂(r) = (1/4)(1 + cos(π r / 2))`` for
    ``|r| < 2`` ([@Yang2009, Eq. 15]). The code uses the closed form of the
    smoothing given after Eq. 13. The kernel differs from ``cosine_1_5``, which has
    support 1.5 and the unit-partition amplitude ``1/3``.

    Args:
        r: The offsets from a marker to the nodes, in lattice units. Any shape.

    Returns:
        The kernel values, the same shape as ``r``.
    """
    a = torch.abs(r)
    out = torch.zeros_like(a)
    pi = torch.pi
    m1 = a <= 1.5
    if torch.any(m1):
        # Use signed r in the inner sin terms (even function overall).
        rr = r[m1]
        out[m1] = (1.0 / (4.0 * pi)) * (
            pi
            + 2.0 * torch.sin((pi / 4.0) * (2.0 * rr + 1.0))
            - 2.0 * torch.sin((pi / 4.0) * (2.0 * rr - 1.0))
        )
    m2 = (a > 1.5) & (a < 2.5)
    if torch.any(m2):
        ar = a[m2]
        out[m2] = (1.0 / (8.0 * pi)) * (
            5.0 * pi - 2.0 * pi * ar - 4.0 * torch.sin((pi / 4.0) * (2.0 * ar - 1.0))
        )
    return out


def yang_peskin_phi_3(r: Tensor) -> Tensor:
    """
    Evaluate the Yang-smoothed three-point Peskin kernel with support ``|r| < 2``.

    Args:
        r: The offsets from a marker to the nodes, in lattice units. Any shape.

    Returns:
        The kernel values, the same shape as ``r``.
    """
    return yang_smooth_from_parent(peskin_phi_3, r)


def yang_peskin_phi_4(r: Tensor) -> Tensor:
    """
    Evaluate the Yang-smoothed four-point Peskin kernel with support ``|r| < 2.5``.

    Args:
        r: The offsets from a marker to the nodes, in lattice units. Any shape.

    Returns:
        The kernel values, the same shape as ``r``.
    """
    return yang_smooth_from_parent(peskin_phi_4, r)


def _kernel_C_s(  # noqa: N802
    phi: Callable[[Tensor], Tensor], support: float, width: int
) -> float:
    """Sum ``φ(0.5 − j)²`` over the stencil of a kernel."""
    x = 0.5
    base = int(torch.ceil(torch.tensor(x - support)).item())
    s = 0.0
    for j in range(width):
        p = float(phi(torch.tensor(x - (base + j), dtype=torch.float64)))
        s += p * p
    return s


PESKIN_3 = DeltaKernel(
    name="peskin_3",
    support=1.5,
    stencil_width=3,
    phi=peskin_phi_3,
    C_s=0.5,
)
PESKIN_4 = DeltaKernel(
    name="peskin_4",
    support=2.0,
    stencil_width=4,
    phi=peskin_phi_4,
    C_s=0.375,
)
PESKIN_6 = DeltaKernel(
    name="peskin_6",
    support=3.0,
    stencil_width=6,
    phi=peskin_phi_6,
    # Σ_j φ₆(r−j)² is r-independent to ~1e-15 [@Bao2016].
    C_s=0.32577761539018646,
)
COSINE_1_5 = DeltaKernel(
    name="cosine_1_5",
    support=1.5,
    stencil_width=3,
    phi=cosine_phi_1_5,
    C_s=0.5,
)
YANG_PESKIN_3 = DeltaKernel(
    name="yang_peskin_3",
    support=2.0,
    stencil_width=4,
    phi=yang_peskin_phi_3,
    C_s=_kernel_C_s(yang_peskin_phi_3, 2.0, 4),
)
YANG_PESKIN_4 = DeltaKernel(
    name="yang_peskin_4",
    support=2.5,
    stencil_width=5,
    phi=yang_peskin_phi_4,
    C_s=_kernel_C_s(yang_peskin_phi_4, 2.5, 5),
)
YANG_COSINE = DeltaKernel(
    name="yang_cosine",
    support=2.5,
    stencil_width=5,
    phi=yang_cosine_phi,
    C_s=_kernel_C_s(yang_cosine_phi, 2.5, 5),
)

DELTA_KERNELS: dict[str, DeltaKernel] = {
    PESKIN_3.name: PESKIN_3,
    PESKIN_4.name: PESKIN_4,
    PESKIN_6.name: PESKIN_6,
    COSINE_1_5.name: COSINE_1_5,
    YANG_PESKIN_3.name: YANG_PESKIN_3,
    YANG_PESKIN_4.name: YANG_PESKIN_4,
    YANG_COSINE.name: YANG_COSINE,
}


def get_delta_kernel(name: str | DeltaKernel | None = None) -> DeltaKernel:
    """
    Resolve an ``ibm.delta`` name to its delta kernel.

    Args:
        name: A registered kernel name, a kernel, or ``None`` for ``peskin_4``. A kernel
            passes through.

    Returns:
        The kernel.

    Raises:
        ValueError: If the name is not a registered kernel.

    Examples:
        >>> import torch
        >>> from neurde.api.obstacles import get_delta_kernel
        >>> kernel = get_delta_kernel()
        >>> kernel.name, kernel.support, kernel.stencil_width
        ('peskin_4', 2.0, 4)

        The weights of the nodes around a marker sum to 1, wherever it lies between
        them:

        >>> nodes = torch.arange(-2, 3, dtype=torch.float64)
        >>> round(kernel.phi(0.3 - nodes).sum().item(), 12)
        1.0
        >>> get_delta_kernel("peskin_5")
        Traceback (most recent call last):
            ...
        ValueError: unsupported ibm.delta 'peskin_5'; known kernels: ...
    """
    if isinstance(name, DeltaKernel):
        return name
    key = "peskin_4" if name is None else name
    try:
        return DELTA_KERNELS[key]
    except KeyError as exc:
        known = ", ".join(sorted(DELTA_KERNELS))
        raise ValueError(
            f"unsupported ibm.delta {key!r}; known kernels: {known}"
        ) from exc
