# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/physics_schemes/shallow_water/shifted.py`: the product form and the lattice
derivative."""

from __future__ import annotations

import math

import pytest
import torch
from neurde.calculators.stencil import LatticeStencil
from neurde.physics_schemes.shallow_water.shifted import (
    OPEN_FACE_GHOST_DEGREE,
    max_stable_celerity,
    max_stable_speed,
    product_form,
    reference_pressure_over_height,
)
from neurde.utils.differences import TAN_HALF_SYMBOL, derivative_weights
from tests.support.physics import lattice, lattice_stencil

THETA_0 = 1.0 / 3.0
PHI_WEIGHTS = derivative_weights(5, TAN_HALF_SYMBOL)


def phi_axis_derivative(
    stencil: LatticeStencil, field: torch.Tensor, axis: int
) -> torch.Tensor:
    """The derivative of the correction ``Phi``: five points, the symbol ``2 tan(k /
    2)``."""
    return stencil.axis_derivative(
        field,
        axis,
        weights=PHI_WEIGHTS,
        degree=OPEN_FACE_GHOST_DEGREE,
    )


def test_the_product_form_has_the_moments_of_its_parameters() -> None:
    """
    The product form has the moments of its parameters.

    [@Hosseini2025, Eq. 16]: sum f = h, sum c f = h xi, sum c_a c_b f = h xi_a xi_b, sum
    c_a² f = h zeta_a.
    """
    d2q9 = lattice("D2Q9")
    generator = torch.Generator().manual_seed(0)
    height = 1.0 + 0.1 * torch.rand(2, 1, 6, 5, generator=generator).double()
    xi = 0.1 * torch.randn(2, 2, 6, 5, generator=generator).double()
    zeta = THETA_0 + 0.05 * torch.rand(2, 2, 6, 5, generator=generator).double()

    f = product_form(height, xi, zeta, d2q9.grad_abscissae)

    c = d2q9.grad_abscissae.to(f)
    torch.testing.assert_close(f.sum(1, keepdim=True), height)
    torch.testing.assert_close(torch.einsum("bq...,qd->bd...", f, c), height * xi)
    xx = torch.einsum("bq...,q->b...", f, c[:, 0] ** 2).unsqueeze(1)
    torch.testing.assert_close(xx, height * zeta[:, :1])
    xy = torch.einsum("bq...,q->b...", f, c[:, 0] * c[:, 1]).unsqueeze(1)
    torch.testing.assert_close(xy, height * xi[:, :1] * xi[:, 1:])


def test_the_periodic_gradient_of_a_sine_is_the_stencils_exact_value() -> None:
    """D2Q9 weights give ``sin(k) cos(k x)`` (``= k cos`` to O(k³)), and no
    y-derivative."""
    n, k = 64, 2 * math.pi / 64
    x = torch.arange(n, dtype=torch.float64)
    field = torch.sin(k * x).view(1, 1, n, 1).expand(1, 1, n, 4).clone()

    grad = lattice_stencil(lattice("D2Q9")).gradient(field)

    expected = (math.sin(k) * torch.cos(k * x)).view(1, n, 1).expand(1, n, 4)
    torch.testing.assert_close(grad[:, 0], expected, rtol=0, atol=1e-13)
    assert float(grad[:, 1].abs().max()) < 1e-13


@pytest.mark.parametrize("walls", (False, True), ids=("no walls", "walls"))
@pytest.mark.parametrize("periodic", (frozenset({0, 1}), frozenset({1})))
def test_the_gradient_is_the_weighted_sum_of_the_links_reads(
    periodic: frozenset[int], walls: bool
) -> None:
    """``(1/theta_0) sum_i w_i c_i psi(x + c_i)`` with each link read as the stencil
    reads it, one axis at a time: wrapped, repeated at an open face, mirrored at a
    wall."""
    n = 9
    d2q9 = lattice("D2Q9")
    stencil = lattice_stencil(d2q9, periodic)
    solid = torch.zeros(n, n, dtype=torch.bool)
    if walls:
        solid[3:5, 4:7] = True
        solid[0, 2] = True
    mask = solid if walls else None
    torch.manual_seed(3)
    field = torch.randn(2, 1, n, n, dtype=torch.float64)
    weights = d2q9.weights(torch.tensor(d2q9.reference_temperature).view(1, 1, 1, 1))

    expected = torch.zeros(2, 2, n, n, dtype=torch.float64)
    for q, link in enumerate(d2q9.grad_abscissae.tolist()):
        moved = field
        for axis, step in enumerate(link):
            if step:
                moved = stencil.read(moved, axis, int(step), solid=mask)
        expected += weights[0, q] * torch.tensor(link).view(1, 2, 1, 1) * moved
    expected /= d2q9.reference_temperature

    torch.testing.assert_close(stencil.gradient(field, mask), expected)


def test_the_diagonal_derivative_takes_each_axis_of_its_own_component() -> None:
    """Five points along the axis only: ``(3/2) sin(k) - (1/4) sin(2k)`` for ``sin(kx)``."""
    n, k = 32, 2 * math.pi / 32
    x = torch.arange(n, dtype=torch.float64)
    vector = torch.zeros(1, 2, n, n, dtype=torch.float64)
    vector[:, 0] = torch.sin(k * x).view(n, 1)
    vector[:, 1] = torch.sin(2 * k * x).view(1, n)

    out = lattice_stencil(lattice("D2Q9")).diagonal_derivative(
        vector, weights=PHI_WEIGHTS, degree=OPEN_FACE_GHOST_DEGREE
    )

    def symbol(q: float) -> float:
        return 1.5 * math.sin(q) - 0.25 * math.sin(2 * q)

    torch.testing.assert_close(
        out[:, 0],
        (symbol(k) * torch.cos(k * x)).view(1, n, 1).expand(1, n, n),
        rtol=0,
        atol=1e-13,
    )
    torch.testing.assert_close(
        out[:, 1],
        (symbol(2 * k) * torch.cos(2 * k * x)).view(1, 1, n).expand(1, n, n),
        rtol=0,
        atol=1e-13,
    )


def test_the_axis_derivative_has_the_symbol_two_tan_of_half_k() -> None:
    """
    ``k + k³/12`` to ``O(k⁵)``: the derivative that cancels the streaming's second.

    difference ``2 (1 - cos k)`` against its centred difference ``sin k``, where the
    centred one is ``k - k³/6``.
    """
    stencil = lattice_stencil(lattice("D2Q9"))
    for n in (16, 32, 64):
        k = 2 * math.pi / n
        x = torch.arange(n, dtype=torch.float64)
        field = torch.sin(k * x).view(1, 1, n, 1).expand(1, 1, n, 4).clone()

        out = phi_axis_derivative(stencil, field, 0)

        measured = float(out[0, 0, 0, 0]) / k
        assert abs(measured - 2 * math.tan(k / 2) / k) < k**4 / 16 + 1e-12


def test_the_axis_derivative_is_exact_on_a_quadratic_up_to_the_cell_at_an_open_face() -> (
    None
):
    """
    Past an open face the five-point derivative reads the quadratic through the three
    cells at the face, so it takes ``f = a + b x + c x^2`` exactly at every cell, the
    face cells included; with the face cell repeated it is off by order one there.

    A periodic axis is untouched.
    """
    n = 12
    x = torch.arange(n, dtype=torch.float64)
    profile = (0.3 - 0.8 * x + 0.05 * x**2).view(1, 1, n, 1).expand(1, 1, n, 4).clone()
    exact = (-0.8 + 0.1 * x).view(1, n, 1).expand(1, n, 4)
    open_stencil = lattice_stencil(lattice("D2Q9"), frozenset({1}))
    wrapped_stencil = lattice_stencil(lattice("D2Q9"))

    open_axis = phi_axis_derivative(open_stencil, profile, 0)[:, 0]
    wrapped = phi_axis_derivative(wrapped_stencil, profile, 0)[:, 0]

    torch.testing.assert_close(open_axis, exact, rtol=0, atol=1e-12)
    assert float((wrapped[:, 0] - exact[:, 0]).abs().max()) > 1.0
    torch.testing.assert_close(wrapped[:, 2:-2], exact[:, 2:-2], rtol=0, atol=1e-12)


def test_the_reference_pressure_is_the_lattice_one_or_the_hydrostatic_one() -> None:
    """``P0 / h``: ``theta_0`` for the lattice split, ``g h / 2`` when ``P0 = P``."""
    height = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64).view(1, 1, 3, 1)

    lattice_split = reference_pressure_over_height("lattice", height, 0.04, THETA_0)
    hydrostatic = reference_pressure_over_height("hydrostatic", height, 0.04, THETA_0)

    torch.testing.assert_close(lattice_split, torch.full_like(height, THETA_0))
    torch.testing.assert_close(hydrostatic, 0.02 * height)


def test_an_unknown_split_is_refused() -> None:
    with pytest.raises(ValueError, match="pressure_split"):
        reference_pressure_over_height("bogus", torch.ones(1, 1, 2, 2), 0.04, THETA_0)


def test_the_stable_celerity_of_case_b_rises_with_the_time_scale() -> None:
    """The exact boundaries are 0.45-0.5, 0.62-0.65, 0.75-0.8, 0.82-0.85, 1.0-1.05."""
    taus = [0.505, 0.52, 0.55, 0.6, 0.7, 0.8, 0.95, 2.0]

    limits = [max_stable_celerity("hydrostatic", tau) for tau in taus]

    assert limits == [0.4, 0.55, 0.7, 0.75, 0.8, 0.9, 1.0, 1.0]
    assert limits == sorted(limits)
    assert (
        max_stable_celerity("lattice", 0.505)
        == max_stable_celerity("lattice", 0.95)
        == 1.0
    )


def test_the_stable_flow_speed_follows_the_wave_speed_and_the_viscosity() -> None:
    """Case B: ``min(g h / 2, tau - 1/2, 0.1)``; Case A: 0.2."""
    assert (
        max_stable_speed("lattice", 0.2, 0.505)
        == max_stable_speed("lattice", 1.0, 0.95)
        == 0.2
    )
    assert max_stable_speed("hydrostatic", 0.2, 0.95) == pytest.approx(0.02)
    assert max_stable_speed("hydrostatic", 0.4, 0.95) == pytest.approx(0.08)
    assert max_stable_speed("hydrostatic", 0.6, 0.95) == 0.1
    assert max_stable_speed("hydrostatic", 0.6, 0.52) == pytest.approx(0.02)
    assert max_stable_speed("hydrostatic", 0.6, 0.5) == 0.0
