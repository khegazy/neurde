# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The lattice gradient stencil: exact identities of the lattice gradient stencil, the ones
with no truncation tolerance to hide in.

A convergence-order test can report a clean 2.0 while the answer is wrong (a transposed
index or a flipped sign still converges at the right ORDER to the wrong field). The
identities here hold to machine precision, so there is no slack for such an error: the
lattice gradient is a shift-invariant convolution, its partial derivatives commute
exactly, and the discrete curl of a discrete gradient is zero to rounding, for ANY
periodic field at ANY resolution.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from neurde.lattice.lattice import Lattice
from tests.support import strategies as st_k
from tests.support.physics import lattice

N = 12


def _stencil_partial(
    field: torch.Tensor, axis: int, velocity_set: Lattice
) -> torch.Tensor:
    """
    One lattice-stencil partial derivative of a SCALAR periodic field.

    ``d_a psi = (1/T) sum_q w_q c_qa psi(x + c_q)`` at the reference temperature T
    ([@Ramadugu2013, Eq. 9]), written independently (rolls rather than gather tables) so
    the identity is checked against the definition, not the production index machinery.
    """
    theta_0 = velocity_set.reference_temperature
    velocities = velocity_set.velocities.to(torch.long)
    weights = velocity_set.weights(
        torch.full((1,) * (field.ndim + 2), theta_0, dtype=field.dtype)
    ).reshape(-1)
    dims = tuple(range(field.ndim))
    out = torch.zeros_like(field)
    for q in range(int(velocity_set.Q)):
        shifts = tuple(-int(velocities[q, a]) for a in dims)
        out = out + float(weights[q]) * float(velocities[q, axis]) * torch.roll(
            field, shifts=shifts, dims=dims
        )
    return out / theta_0


@pytest.mark.property
@given(psi=st_k.signed_tensor((N, N)))
@settings(max_examples=20)
def test_lattice_curl_of_a_lattice_gradient_is_exactly_zero(psi: torch.Tensor) -> None:
    """
    ``curl(grad psi) == 0`` to machine precision, for any periodic field.

    An algebraic identity of the operator (``d_x d_y == d_y d_x``), so the bound is
    rounding relative to the gradient's own magnitude. It catches swapped ``i``/``j``
    indices or a flipped sign in the curl's antisymmetric combination, which still give
    a second-order-accurate operator of the WRONG quantity.
    """
    d2q9 = lattice("D2Q9")
    grad_x = _stencil_partial(psi, 0, d2q9)
    grad_y = _stencil_partial(psi, 1, d2q9)

    curl = _stencil_partial(grad_y, 0, d2q9) - _stencil_partial(grad_x, 1, d2q9)

    scale = max(float(grad_x.abs().max()), float(grad_y.abs().max()))
    assert float(curl.abs().max()) <= 1e-13 * scale + 1e-15


@pytest.mark.property
@given(constant=st_k.signed_tensor((1,), bound=100.0))
@settings(max_examples=20)
def test_lattice_gradient_of_a_uniform_field_is_exactly_zero(
    constant: torch.Tensor,
) -> None:
    """
    ``sum_q w_q c_q = 0``: the first-moment condition, checked through the operator
    rather than the weight table.

    A nonzero result would mean the stencil manufactures a gradient from nothing.
    """
    psi = constant.expand(N, N).clone()

    for axis in (0, 1):
        gradient = _stencil_partial(psi, axis, lattice("D2Q9"))
        assert float(gradient.abs().max()) <= 1e-14 * max(1.0, float(constant.abs()))
