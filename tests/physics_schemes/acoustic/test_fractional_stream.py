# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A medium whose links are not a whole number of cells long, on the real solver: the
stream interpolates each population along its link (`StandardStream.link_pulls`).

A cell of link scale ``n = m + alpha`` pulls the value at the departure point
``x - n e_i``, which is ``sum_k L_k(alpha) f(x - (m + k) e_i)``: the Lagrange weights of
the nodes along the link. Three things follow and are checked: the weights reproduce a
polynomial of the kernel's degree exactly (the offsets and signs are right, the diagonal
links included), the sum of a population is conserved by a uniform displacement, and the
medium is what it says, a wave of sound speed ``n c_s`` that dies as Eq. 36 says. The
standing wave fits the angular frequency to the lattice's own dispersion and the decay to
a few parts in a thousand with a cubic kernel; a linear one is the interpolation's
damping on top of the viscosity's.
"""

from __future__ import annotations

import logging
import math

import pytest
import torch
from neurde.solver.lbm.stream.fixed.standard import StreamTap
from neurde.solver.lbm.stream.interpolation import BSplineKernel
from tests.support.acoustic_interface import CUBIC, Medium, layered
from tests.support.acoustic_standing_wave import (
    SOUND_SPEED,
    standing_wave,
    uniform_medium,
)
from tests.support.assertions import present
from tests.support.cases import compose_case
from tests.support.lbm import acoustic_physics, lbm_solver
from tests.support.solvers import build_solver, fresh_solver_for

CELLS = 92
"""Cells of the wave: 61 to 37 points per wavelength at the scales below."""

STEPS = 500
"""A little under five periods of the slowest wave below."""

TAU = 0.6


def stream_of(n: float, *overrides: str, grid: str = "[40,12]"):
    solver = fresh_solver_for(
        "testing/minimal",
        "~case.physics.forcing_term",
        f"case.discretization.spatial.grid={grid}",
        uniform_medium(n),
        *overrides,
    )
    return lbm_solver(solver).transport, lbm_solver(solver).lattice.integer_links.long()


@pytest.mark.parametrize("n", [1.3, 2.7], ids=["fraction-0.3", "fraction-0.7"])
@pytest.mark.parametrize("degree", [3, 5])
def test_the_pulled_value_is_the_polynomial_at_the_departure_point(
    n: float, degree: int
) -> None:
    """Exact for a polynomial of the kernel's degree in each coordinate: the departure
    point of the link ``(+1, 0)`` is ``x - n``, of ``(-1, 1)`` it is ``(x + n, y - n)``."""
    stream, links = stream_of(n, f"solver.interpolation.degree={degree}")
    x = torch.arange(40, dtype=torch.float64)[:, None]
    y = torch.arange(12, dtype=torch.float64)[None, :]

    def poly(t: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [(0.1 * (k + 1)) * (t / 10.0) ** k for k in range(degree + 1)]
        ).sum(dim=0)

    pulled = stream.pull((poly(x) + 0 * y)[None, None])[0]
    for q, (ex, _) in enumerate(links.tolist()):
        expected = poly(x - n * ex) + 0 * y
        assert torch.allclose(
            pulled[q, 8:-8], expected[8:-8], rtol=1e-12, atol=1e-12
        ), (q, n, degree)


def test_a_uniform_fractional_displacement_conserves_the_sum_of_every_population() -> (
    None
):
    stream, _ = stream_of(1.3, "solver.interpolation.degree=3")
    generator = torch.Generator().manual_seed(0)
    field = torch.rand(1, 1, 40, 12, generator=generator, dtype=torch.float64)

    pulled = stream.pull(field)

    assert torch.allclose(
        pulled.sum(dim=(2, 3)), field.sum().expand(1, 9), rtol=1e-13, atol=0
    )


@pytest.mark.parametrize("n", [1.3, 2.7])
def test_a_fractional_medium_rings_at_its_sound_speed_and_dies_as_eq_36_says(
    n: float,
) -> None:
    wave = standing_wave(
        cells=CELLS,
        tau=TAU,
        steps=STEPS,
        rows=6,
        link_scale=n,
        overrides=("solver.interpolation.degree=3",),
    )
    omega = n * SOUND_SPEED * 2.0 * math.pi / CELLS

    assert wave.omega == pytest.approx(omega, rel=2e-3)
    assert wave.quality_factor == pytest.approx(1 / (2 * omega * (TAU - 0.5)), rel=1e-2)


def test_a_linear_kernel_damps_a_fractional_medium_well_past_its_viscosity(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    The interpolation's own attenuation adds to Eq.

    36's, so ``Q`` is about half: the
    reason for the warning, and for a cubic kernel at least in an acoustic medium.
    """
    with caplog.at_level(logging.WARNING):
        wave = standing_wave(cells=CELLS, tau=TAU, steps=STEPS, rows=6, link_scale=1.5)
    omega = 1.5 * SOUND_SPEED * 2.0 * math.pi / CELLS

    assert wave.quality_factor < 0.6 / (2 * omega * (TAU - 0.5))
    assert "interpolated with degree 1" in caplog.text


def test_a_neumann_face_pulls_what_its_neighbour_pulls_by_every_tap() -> None:
    """The face rewrites its row of every table, the weights too, so it composes with
    the interpolation."""
    solver = build_solver(
        compose_case(
            "testing/minimal",
            (
                "~case.boundary_conditions",
                "~case.physics.forcing_term",
                "case.discretization.spatial.grid=[12,12]",
                "++case.boundary_conditions={x: {low: {type: neuman}, high: {type: "
                "neuman}}, y: {low: {type: neuman}, high: {type: neuman}}}",
                "solver.interpolation.degree=3",
                uniform_medium(1.5),
            ),
        )
    )[0]
    stream = lbm_solver(solver).transport

    assert len(present(stream).taps) > 4, (
        "the cut stencils at the faces are taps of their own"
    )
    for tap in present(stream).taps:
        for table in (*tap.spatial_indices, tap.weight):
            assert table is not None
            assert torch.equal(table[0, :, 0], table[0, :, 1])
            assert torch.equal(table[0, :, -1], table[0, :, -2])


def test_a_face_rewrite_reaches_the_weights_too() -> None:
    """Where the weights differ from cell to cell (they do at an interface) the face's
    row of them is its neighbour's like the cells."""
    stream, _ = stream_of(1.3, "solver.interpolation.degree=3")
    ramp = torch.arange(40.0, dtype=torch.float64)[None, None, :, None].expand(
        1, 1, 40, 12
    )
    stream.taps[0] = StreamTap.on_grid(
        stream.taps[0].spatial_indices, ramp.clone(), True
    )

    stream.map_tables(lambda table: table + 1)

    assert torch.equal(stream.taps[0].weight, ramp + 1)
    assert stream.taps[0].coefficients, "and says what the pull is of"


def test_a_stencil_does_not_reach_past_an_interface() -> None:
    """A population is interpolated in its own medium only: a field that is one value in
    each layer is pulled as that value by every link that does not cross the interface
    (a stencil that reached the other layer would mix the two). What crosses is the
    scatter's, and the stream's value for it is not used."""
    depth = 40
    solver = fresh_solver_for(
        "testing/minimal",
        "~case.physics.forcing_term",
        f"case.discretization.spatial.grid=[{depth},6]",
        layered(Medium(1.3), Medium(2.7), depth // 2),
        *CUBIC,
    )
    scatter = acoustic_physics(solver).interface_scatter
    assert scatter is not None
    layers = torch.where(torch.arange(depth) < depth // 2, 1.0, 100.0).double()
    field = layers[None, None, :, None].expand(1, 1, depth, 6)

    pulled = present(lbm_solver(solver).transport).pull(field)

    crossing = torch.zeros_like(pulled, dtype=torch.bool)
    crossing[0, scatter.link, *scatter.cell] = True
    assert crossing.any() and not crossing.all()
    own = field.expand_as(pulled)
    assert torch.allclose(pulled[~crossing], own[~crossing], rtol=1e-12)


def test_a_stencil_next_to_an_interface_is_centred_when_it_fits_and_quadratic_when_not() -> (
    None
):
    """
    Where the cells of a centred cubic stencil are in the cell's own layer it pulls a
    cubic exactly; where an interface cuts it, the stencil leans to one side and drops
    to degree `CUT_STENCIL_DEGREE`, which pulls a quadratic exactly (a leaning stencil
    of a higher degree amplifies, `neurde.constants`).

    A departure point between the last cell and the interface is taken at that cell.
    """
    depth = 40
    solver = fresh_solver_for(
        "testing/minimal",
        "~case.physics.forcing_term",
        f"case.discretization.spatial.grid=[{depth},6]",
        layered(Medium(1.3), Medium(2.7), depth // 2),
        *CUBIC,
    )
    physics, stream = (
        acoustic_physics(solver),
        lbm_solver(solver).transport,
    )
    scatter = physics.interface_scatter
    assert scatter is not None
    x = torch.arange(depth, dtype=torch.float64)
    upper = x < depth // 2

    def polynomial(t: torch.Tensor, layer: torch.Tensor, degree: int) -> torch.Tensor:
        first = 1.0 + 0.3 * t - 0.02 * t**2
        second = 5.0 - 0.1 * t + 0.01 * t**2
        if degree == 3:
            first, second = first + 0.001 * t**3, second + 0.01 * t**3
        return torch.where(layer, first, second)

    behind, ahead = present(present(stream).line_room())
    behind, ahead = behind[0, :, :, 0], ahead[0, :, :, 0]
    n = present(physics.medium).links.scale[0, 0, :, 0]
    whole = n.floor().long()[None, :]
    step = lbm_solver(solver).lattice.integer_links[:, 0].double()[:, None]
    departure = x[None, :] - torch.minimum(n[None, :], behind.double()) * step
    crossing = torch.zeros_like(behind, dtype=torch.bool)
    crossing[scatter.link, scatter.cell[0]] = True
    centred = (whole + 2 <= behind) & (whole - 1 >= -ahead) & ~crossing

    for degree, where in ((3, centred), (2, ~crossing)):
        field = polynomial(x, upper, degree)[None, None, :, None].expand(1, 1, depth, 6)
        pulled = present(stream).pull(field)[0, :, :, 0]
        expected = polynomial(departure, upper[None, :].expand_as(departure), degree)
        assert (where & (behind < 6)).any(), "some of them next to the interface"
        assert torch.allclose(pulled[where], expected[where], rtol=1e-10, atol=1e-10), (
            degree
        )
    assert (~centred & ~crossing).any(), "some of them are cut"


GAIN_KERNELS = [
    *(
        pytest.param(f"solver.interpolation.degree={degree}", id=f"lagrange{degree}")
        for degree in range(1, 6)
    ),
    pytest.param("solver.interpolation={family: bspline, degree: 3}", id="bspline3"),
    pytest.param("solver.interpolation={family: bspline, degree: 5}", id="bspline5"),
]
WAVENUMBERS = torch.linspace(0.0, math.pi, 65, dtype=torch.float64)


def largest_gain(solver, skip: torch.Tensor | None = None) -> float:
    """
    The largest factor ``|H|`` over wavenumber, link along the first axis and cell that
    one pull of the stream gives a Fourier mode, ``H = sum_j w_j exp(-i k s_j)`` over
    the taps that pull from ``s_j`` cells behind, with the spline's filter on the taps
    that pull its coefficients.

    Above one a mode grows every step. Cells in *skip* (``(Q, cells)``) are left out.
    """
    stream = lbm_solver(solver).transport
    cells = int(present(stream).spatial_grid[0])
    x = torch.arange(cells)
    filtered = torch.ones(len(WAVENUMBERS), dtype=torch.float64)
    kernel = present(stream).kernel
    if isinstance(kernel, BSplineKernel):
        filtered = kernel.prefilter_response(WAVENUMBERS)
    worst = 0.0
    for q, (ex, _) in enumerate(
        lbm_solver(solver).lattice.integer_links.long().tolist()
    ):
        if ex == 0:
            continue
        response = torch.zeros(len(WAVENUMBERS), cells, dtype=torch.complex128)
        for tap in present(stream).taps:
            index = tap.spatial_indices[0][0, q, :, 0]
            behind = ((x - index + cells // 2) % cells - cells // 2) * ex
            weight = 1.0
            if tap.weight is not None:
                weight = tap.weight[0, min(q, tap.weight.shape[1] - 1), :, 0]
            term = weight * torch.exp(-1j * WAVENUMBERS[:, None] * behind[None, :])
            response += term * (filtered[:, None] if tap.coefficients else 1.0)
        gain = response.abs()
        if skip is not None:
            gain[:, skip[q]] = 0.0
        worst = max(worst, float(gain.max()))
    return worst


@pytest.mark.parametrize("kernel", GAIN_KERNELS)
@pytest.mark.parametrize("n", [1.1, 1.5, 1.7, 2.7])
def test_no_pull_of_a_fractional_medium_amplifies_a_mode(kernel: str, n: float) -> None:
    """A pull that gives some Fourier mode a factor above one grows it every step, however
    slowly: a stencil pushed to start at the cell (``start >= 0``) leaned downwind and did
    so for the quintic kernel between ``n = 1`` and 2 (1.06 at 1.7); a centred stencil
    never does. Rounding error starts the growth, so a uniform run does not show it for
    thousands of steps."""
    solver = fresh_solver_for(
        "testing/minimal",
        "~case.physics.forcing_term",
        "case.discretization.spatial.grid=[40,12]",
        uniform_medium(n),
        kernel,
    )

    assert largest_gain(solver) <= 1.0 + 1e-9


@pytest.mark.parametrize("kernel", GAIN_KERNELS)
def test_no_pull_next_to_an_interface_amplifies_a_mode(kernel: str) -> None:
    """The stencils an interface cuts lean to one side whatever the kernel, and amplify
    unless their degree is low: 1.18 at degree 3 and 2.5 at 5 (`CUT_STENCIL_DEGREE`).
    The links that cross are the scatter's and not the stream's."""
    depth = 200
    solver = fresh_solver_for(
        "testing/minimal",
        "~case.physics.forcing_term",
        f"case.discretization.spatial.grid=[{depth},4]",
        layered(Medium(1.3), Medium(2.7, 1.25), depth // 2),
        kernel,
    )
    scatter = acoustic_physics(solver).interface_scatter
    assert scatter is not None
    crossing = torch.zeros(lbm_solver(solver).lattice.Q, depth, dtype=torch.bool)
    crossing[scatter.link, scatter.cell[0]] = True

    assert largest_gain(solver, skip=crossing) <= 1.0 + 1e-9


@pytest.mark.parametrize(
    ("n", "degree", "behind"),
    [
        (1.3, 3, {0, 1, 2, 3}),
        (1.3, 5, {-1, 0, 1, 2, 3, 4}),
        (2.7, 5, {0, 1, 2, 3, 4, 5}),
    ],
)
def test_a_stencil_is_centred_on_the_departure_point_and_reaches_ahead_of_the_cell(
    n: float, degree: int, behind: set[int]
) -> None:
    """
    The cells it pulls from, in steps behind the cell along the link ``(+1, 0)``: a
    negative one is a cell ahead of it.

    At 1.3 the quintic stencil's first node is a cell ahead; started at the cell it
    leans downwind.
    """
    stream, links = stream_of(n, f"solver.interpolation.degree={degree}")
    link = links.tolist().index([1, 0])

    pulled_from = {
        20 - int(tap.spatial_indices[0][0, link, 20, 0]) for tap in stream.taps
    }

    assert pulled_from == behind
