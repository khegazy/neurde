# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/calculators/stencil.py`: the lattice-stencil derivative a lattice host gives
the calculators of curls and divergences, against the analytic curl of a shear wave on a
periodic grid built independently of the stream, and the shift indices a host hands
it."""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given, settings
from neurde.calculators.stencil import shifted_partials
from neurde.lattice.lattice import Lattice
from neurde.lattice.link_indices import shifted_cell_indices
from neurde.utils.differences import curl
from tests.support import strategies as st_k
from tests.support.calculators import IN_PLACE_MESSAGE, is_pure
from tests.support.lbm import lbm_solver
from tests.support.physics import lattice
from tests.support.solvers import solver_for


def _periodic_shift_indices(
    velocity_set: Lattice, grid: tuple[int, int]
) -> list[torch.Tensor]:
    """
    Per-axis periodic ``x + c_q`` gather indices, built independently.

    The production path hands the calculator the indices the streaming operator builds;
    rebuilding them here keeps the stencil checks definitional.
    """
    velocities = velocity_set.integer_links.to(torch.long)
    coords = torch.meshgrid(*[torch.arange(n) for n in grid], indexing="ij")
    return [
        (coords[axis].unsqueeze(0) + velocities[:, axis].view(-1, 1, 1)) % grid[axis]
        for axis in range(len(grid))
    ]


def test_the_lattice_curl_does_not_mutate_the_velocity(
    d2q9: Lattice,
) -> None:
    """The stencil calculators read a shifted velocity field; they must not write it."""
    n = 8
    torch.manual_seed(2)
    velocity = torch.randn(1, 2, n, n, dtype=torch.float64) * 0.01
    shifts = _periodic_shift_indices(d2q9, (n, n))

    assert is_pure(lambda u: curl(shifted_partials(u, d2q9, shifts), 2), velocity), (
        f"The lattice curl {IN_PLACE_MESSAGE}"
    )


def _shear_wave(n: int, amplitude: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``u_y = A sin(kx)`` on an n x n periodic grid, and its analytic curl."""
    k = 2.0 * math.pi / n
    x = torch.arange(n, dtype=torch.float64).reshape(1, 1, n, 1).expand(1, 1, n, n)
    velocity = torch.zeros(1, 2, n, n, dtype=torch.float64)
    velocity[:, 1] = amplitude * torch.sin(k * x[:, 0])
    analytic = amplitude * k * torch.cos(k * x[:, 0]).unsqueeze(1)
    return velocity, analytic


def _lattice_vorticity(velocity: torch.Tensor, d2q9: Lattice, n: int) -> torch.Tensor:
    shifts = _periodic_shift_indices(d2q9, (n, n))
    return curl(shifted_partials(velocity, d2q9, shifts), 2)


@pytest.mark.parametrize("shifts", ([0.0, 0.0], [0.2, 0.0], [0.2, 0.1]))
def test_a_global_lattice_shift_does_not_enter_the_partial_derivative(
    shifts: list[float],
) -> None:
    """
    The cells are gathered along the integer links, so the weights' links are those:

    a shifted lattice differentiates a ramp exactly and the curl of a uniform flow is
    zero (it was ``(s_0 u_1 - s_1 u_0) / theta_0``).
    """
    n = 12
    velocity_set = lattice("D2Q9", shifts=shifts)
    indices = _periodic_shift_indices(velocity_set, (n, n))
    ramp = (0.1 * torch.arange(n, dtype=torch.float64)).view(1, 1, n, 1)
    ramp = ramp.expand(1, 2, n, n).contiguous()
    uniform = torch.tensor([0.3, -0.2], dtype=torch.float64).view(1, 2, 1, 1)

    slope = shifted_partials(ramp, velocity_set, indices)(0, 0)
    curl_of_uniform = curl(
        shifted_partials(
            uniform.expand(1, 2, n, n).contiguous(), velocity_set, indices
        ),
        2,
    )

    torch.testing.assert_close(slope[0, 0, 1:-1], torch.full((n - 2, n), 0.1).double())
    assert float(curl_of_uniform.abs().max()) < 1e-14


def test_lattice_vorticity_converges_to_the_analytic_curl_at_second_order(
    d2q9: Lattice,
) -> None:
    """
    The isotropy-weighted lattice gradient is a SECOND-ORDER curl.

    The stencil is ``d_i u_j = (1/T) sum_q w_q c_qi u_j(x + c_q)`` with T DEFINED by
    the weights' own second moment ([@Ramadugu2013, Eqs. 2, 9 and 11]; the same
    static-weight form is [@DeRosis2021, Eq. 56]); its truncation error is
    ``O((k dx)^2)``. Rather than a tolerance fitted to one resolution, this resolves
    the same wave on two grids and checks the error falls by the factor 4 that halving
    ``k dx`` demands, an observed order of accuracy in the sense of [@Roache1994]: a
    first-order stencil gives 2, a wrong one no clean rate.

    No unit-system test can check this producer: the stencil is scale-equivariant, so
    a wrong weight or a transposed index survives every equivalence comparison.
    """

    def relative_error(n: int) -> tuple[float, torch.Tensor, torch.Tensor]:
        velocity, analytic = _shear_wave(n, 0.01)
        computed = _lattice_vorticity(velocity, d2q9, n)
        error = float((computed - analytic).abs().max()) / float(analytic.abs().max())
        return error, computed, analytic

    coarse_error, _, _ = relative_error(32)
    fine_error, fine, fine_exact = relative_error(64)

    assert coarse_error < 2.0e-2, f"even the coarse error is large: {coarse_error:.3e}"
    observed_order = math.log2(coarse_error / fine_error)
    assert 1.8 < observed_order < 2.2, (
        f"lattice vorticity converges at order {observed_order:.3f}, not 2 "
        f"(errors {coarse_error:.3e} at n=32, {fine_error:.3e} at n=64)"
    )
    # omega_z = d_x u_y - d_y u_x is positive where cos(kx) > 0: a sign flip is a
    # classic curl bug that magnitude-only comparisons miss.
    peak = int(torch.argmax(fine_exact.flatten()))
    assert float(fine.flatten()[peak]) > 0.0, "vorticity sign is inverted"


@pytest.mark.property
@given(
    ux=st_k.finite_floats(-0.1, 0.1),
    uy=st_k.finite_floats(-0.1, 0.1),
)
@settings(max_examples=20)
def test_lattice_vorticity_of_a_uniform_field_is_zero(
    d2q9: Lattice, ux: float, uy: float
) -> None:
    """
    A uniform flow has no vorticity: the isotropy weights sum to zero against each
    velocity component, so a constant field cancels term by term.
    """
    n = 8
    velocity = torch.zeros(1, 2, n, n, dtype=torch.float64)
    velocity[:, 0] = ux
    velocity[:, 1] = uy

    vorticity = _lattice_vorticity(velocity, d2q9, n)

    assert float(vorticity.abs().max()) < 1e-15


def test_lattice_vorticity_is_independent_of_the_thermodynamic_gas_properties(
    d2q9: Lattice,
) -> None:
    """
    The curl of a velocity field is KINEMATIC: it depends on no gamma and no R.

    The divisor used to be ``gamma*R*T``, so a compressible run with air's gamma = 1.4
    recorded a vorticity 1/1.4 times the true value; every unit-system equivalence test
    missed it because both legs carry the same wrong factor. The correct divisor is the
    weights' own second moment theta_0 [@Ramadugu2013, Eq. 9], a lattice constant, so
    the stencil reproduces the analytic curl whatever gas the physics describes and takes
    no thermodynamic input at all.
    """
    n = 32
    velocity, analytic = _shear_wave(n, 0.01)
    computed = _lattice_vorticity(velocity, d2q9, n)

    assert float((computed - analytic).abs().max()) < 2.0e-2 * float(
        analytic.abs().max()
    )
    torch.testing.assert_close(
        _lattice_vorticity(velocity, d2q9, n), computed, rtol=0.0, atol=0.0
    )


def test_an_lbm_solver_differentiates_over_the_cells_its_stream_wraps() -> None:
    solver = lbm_solver(solver_for("testing/minimal"))
    grid = tuple(solver.context.layout.local_grid)
    field = torch.randn(1, 2, *grid, dtype=torch.float64)
    plus = shifted_cell_indices(
        grid,
        solver.lattice.integer_links,
        sign=1,
        periodic_axes=solver.transport.periodic_axes,
    )

    got = solver.partials(field)
    want = shifted_partials(field, solver.lattice, [table[0] for table in plus])

    for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        torch.testing.assert_close(got(i, j), want(i, j))
