# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/kinetic/polynomials/hermite/basis.py`: the dimension-generic moment and Hermite
core of the Grad machinery.

What is pinned is the mathematics, not a particular implementation of it: the exponent
tables, raw moments are the definition sums, the per-axis Hermite bases are the scaled
polynomials, and every reconstruction equals its sequential-fold / Gram-solve reference.
Layouts are live: populations ``(B, Q, *spatial)``, velocities ``(B, Q, D, *spatial)``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest
import torch
from hypothesis import given, settings
from neurde.kinetic.contracts import GradPopulationContract, NodeFrame
from neurde.kinetic.polynomials.hermite.basis import (
    grad_tables,
    hermite_basis,
    hermite_coeffs_from_raw_moments,
    moment_exponents,
    moments,
    moments_from_frame,
    moments_from_velocities,
    tensor_product_hermite_reconstruct,
)
from neurde.utils.tensor import dtype_tiny
from tests.support import strategies as st_k
from tests.support.assertions import ATOL, RTOL
from tests.support.physics import gauss_hermite_lattice

DT = torch.float64
FLOOR = float(dtype_tiny(DT))


def _definition_moments(
    populations: torch.Tensor,
    velocities: torch.Tensor,
    exponents: Sequence[tuple[int, ...]],
) -> torch.Tensor:
    """The raw moments by their definition: ``sum_q f_q prod_a v_{q,a}^{e_a}``."""
    columns = []
    for exponent in exponents:
        term = populations
        for axis, power in enumerate(exponent):
            term = term * velocities[:, :, axis] ** power
        columns.append(term.sum(dim=1))
    return torch.stack(columns, dim=1)


# --------------------------------------------------------------------------- #
# Exponent tables
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("velocity_dim", "max_order", "expected"),
    [
        (1, 3, ((0,), (1,), (2,), (3,))),
        (
            2,
            2,
            ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)),
        ),
        (
            3,
            2,
            (
                (0, 0, 0),
                (1, 0, 0),
                (0, 1, 0),
                (0, 0, 1),
                (2, 0, 0),
                (1, 1, 0),
                (1, 0, 1),
                (0, 2, 0),
                (0, 1, 1),
                (0, 0, 2),
            ),
        ),
    ],
    ids=("1d", "2d", "3d"),
)
def test_moment_exponents_canonical_order(
    velocity_dim: int, max_order: int, expected: tuple[tuple[int, ...], ...]
) -> None:
    """The neurde Grad ordering: by total degree, descending in the first component."""
    assert moment_exponents(velocity_dim, max_order) == expected


@pytest.mark.property
@pytest.mark.parametrize("max_order", [0, 1, 2, 3, 4])
@given(dim=st_k.spatial_dimensions())
@settings(max_examples=10)
def test_moment_exponents_are_a_graded_simplex(dim: int, max_order: int) -> None:
    """``C(D + order, D)`` exponents, non-decreasing in total degree, none repeated."""
    exponents = moment_exponents(dim, max_order)
    degrees = [sum(e) for e in exponents]
    assert len(exponents) == math.comb(dim + max_order, dim)
    assert len(set(exponents)) == len(exponents)
    assert degrees == sorted(degrees)
    assert max(degrees) == max_order


# --------------------------------------------------------------------------- #
# Raw moments
# --------------------------------------------------------------------------- #


@pytest.mark.property
@pytest.mark.parametrize("max_order", [2, 3])
@given(sample=st_k.moment_samples())
@settings(max_examples=15)
def test_moments_equal_the_definition_sums(
    sample: st_k.MomentSample, max_order: int
) -> None:
    """The stacked and the keyed entry points are ``sum_q f v^e`` per exponent."""
    exponents = moment_exponents(sample.dim, max_order)
    expected = _definition_moments(sample.populations, sample.velocities, exponents)
    stacked = moments(sample.populations, sample.velocities, exponents)
    keyed = moments_from_velocities(sample.populations, sample.velocities, exponents)
    torch.testing.assert_close(stacked, expected, rtol=RTOL, atol=ATOL)
    for i, exponent in enumerate(exponents):
        torch.testing.assert_close(
            keyed[exponent], expected[:, i], rtol=RTOL, atol=ATOL
        )


@pytest.mark.property
@given(sample=st_k.population_samples())
@settings(max_examples=15)
def test_moments_from_frame_are_taken_in_the_peculiar_frame(
    sample: st_k.PopulationSample,
) -> None:
    """``moments_from_frame`` is the definition sum over the lattice's peculiar
    velocities."""
    frames = sample.frames
    lat = gauss_hermite_lattice(frames.dim)
    frame = NodeFrame(velocity=frames.u_src, temperature=frames.T_src)
    exponents = moment_exponents(frames.dim, 3)
    v = lat.peculiar_velocities(frames.u_src, frames.T_src)
    expected = _definition_moments(sample.populations, v, exponents)
    got = moments_from_frame(sample.populations, lat, frame, exponents)
    for i, exponent in enumerate(exponents):
        torch.testing.assert_close(got[exponent], expected[:, i], rtol=RTOL, atol=ATOL)


def test_grad_tables_are_built_once_per_lattice_and_precision() -> None:
    """The constants of the expansion are a function of the velocity set and the
    precision alone: asked twice they are the same object, in another precision they
    are another, and what they hold is the definition."""
    lat = gauss_hermite_lattice(2)
    tables = grad_tables(lat, grad_abscissae=False, dtype=DT)
    single = grad_tables(lat, grad_abscissae=False, dtype=torch.float32)

    assert grad_tables(lat, grad_abscissae=False, dtype=DT) is tables
    assert single is not tables
    assert single.c.dtype == torch.float32
    assert tables.c.dtype == DT
    TL = lat.velocities.new_tensor(lat.reference_temperature)
    for ours, expected in zip(
        tables.bases(3), hermite_basis(lat.velocities, TL, 3), strict=True
    ):
        assert all(torch.equal(a, b) for a, b in zip(ours, expected, strict=True))
    assert tables.bases(3) is tables.bases(3)
    exponents = moment_exponents(2, 3)
    assert tables.design(3, exponents) is tables.design(3, exponents)
    assert tables.design(3, exponents).shape == (len(exponents), lat.Q)
    smaller = moment_exponents(2, 2)
    assert tables.design(3, smaller).shape == (len(smaller), lat.Q)
    assert tables.design(3, exponents).shape[0] != tables.design(3, smaller).shape[0]


# --------------------------------------------------------------------------- #
# Reconstruction
# --------------------------------------------------------------------------- #


@pytest.mark.property
@pytest.mark.parametrize(
    ("family", "order"),
    [(GradPopulationContract.F, 3), (GradPopulationContract.G, 2)],
    ids=("f", "g"),
)
@given(sample=st_k.population_samples(n=3))
@settings(max_examples=10)
def test_tensor_product_reconstruct_matches_the_sequential_fold(
    sample: st_k.PopulationSample, family: GradPopulationContract, order: int
) -> None:
    """The batched einsum over coefficients is the fold over the exponent order."""
    frames = sample.frames
    lat = gauss_hermite_lattice(frames.dim)
    c = lat.velocities
    TL = c.new_tensor(lat.reference_temperature)
    exponents = moment_exponents(frames.dim, order)
    measured = moments_from_frame(
        sample.populations,
        lat,
        NodeFrame(velocity=frames.u_src, temperature=frames.T_src),
        exponents,
    )
    coeffs = hermite_coeffs_from_raw_moments(
        measured,
        frames.u_dst.movedim(1, -1),
        frames.T_dst[:, 0],
        TL,
        exponents,
        max_order=order,
        floor=FLOOR,
    )
    bases = hermite_basis(c, TL, order)
    zero = torch.zeros_like(sample.populations)
    einsum = tensor_product_hermite_reconstruct(coeffs, bases, zero.clone())

    spatial_rank = zero.ndim - 2
    fold = zero.clone()
    for exponent in coeffs:
        term = coeffs[exponent].unsqueeze(1)
        for axis, power in enumerate(exponent):
            term = term * bases[axis][power].reshape(1, -1, *([1] * spatial_rank))
        fold = fold + term
    torch.testing.assert_close(einsum, fold, rtol=RTOL, atol=1e-12)


@pytest.mark.parametrize("TL", [1.0, 1 / 3, 0.7])
def test_the_hermite_basis_is_the_scaled_polynomials_of_each_axis(TL: float) -> None:
    """
    ``H_k(c) = He_k(c / sqrt(T_L)) / (k! T_L^(k/2))``, written out to order 3:

    ``H_1 = c / T_L``, ``H_2 = (c^2 - T_L) / (2 T_L^2)``,
    ``H_3 = (c^3 - 3 T_L c) / (6 T_L^3)``.
    """
    c = torch.linspace(-3.0, 3.0, 12, dtype=DT).reshape(6, 2)
    bases = hermite_basis(c, torch.tensor(TL, dtype=DT), 3)

    assert len(bases) == 2
    for axis, basis in enumerate(bases):
        x = c[:, axis]
        expected = [
            torch.ones_like(x),
            x / TL,
            (x**2 - TL) / (2.0 * TL**2),
            (x**3 - 3.0 * TL * x) / (6.0 * TL**3),
        ]
        assert len(basis) == 4
        for got, want in zip(basis, expected, strict=True):
            torch.testing.assert_close(got, want, rtol=RTOL, atol=ATOL)
