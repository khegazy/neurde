# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The B-spline kernel for a medium whose links are not a whole number of cells long
(`StandardStream.link_pulls`, `StandardStream.link_coefficients`).

The spline's coefficients are the field filtered along each link once; a cell then pulls
``degree + 1`` of them weighted by the spline at its own departure point, so the filter is
the same for every cell and every fraction ([@Unser1993a; @Unser1993b; @Thevenaz2000]). The filter reaches
tens of cells and the field jumps across an interface or an open face, so a cell uses the
spline only where the whole line its coefficients read lies in its own medium
(`StandardStream.spline_cells`); next to one it uses the Lagrange kernel, cut to a degree
that does not amplify (`neurde.constants.CUT_STENCIL_DEGREE`).
"""

from __future__ import annotations

import math

import pytest
import torch
from tests.physics_schemes.acoustic.test_fractional_stream import stream_of
from tests.support.acoustic_interface import Medium, layered
from tests.support.acoustic_standing_wave import SOUND_SPEED, standing_wave
from tests.support.assertions import present
from tests.support.lbm import acoustic_physics, lbm_solver
from tests.support.solvers import fresh_solver_for

SPLINES = [
    pytest.param("solver.interpolation={family: bspline, degree: 3}", 3, id="cubic"),
    pytest.param("solver.interpolation={family: bspline, degree: 5}", 5, id="quintic"),
]


@pytest.mark.parametrize(("kernel", "degree"), SPLINES)
@pytest.mark.parametrize("n", [1.3, 2.7], ids=["fraction-0.3", "fraction-0.7"])
def test_the_spline_pulls_a_polynomial_of_its_degree_exactly(
    kernel: str, degree: int, n: float
) -> None:
    """
    Cardinal spline interpolation reproduces polynomials of the spline's degree: the.

    departure point of the link ``(+1, 0)`` is ``x - n``, of ``(-1, 1)`` it is ``(x + n,
    y - n)``. Far enough from the ends of the periodic box for the filter's wrap.
    """
    cells = 200
    stream, links = stream_of(n, kernel, grid=f"[{cells},12]")
    assert any(tap.coefficients for tap in stream.taps)
    x = torch.arange(cells, dtype=torch.float64)[:, None]
    y = torch.arange(12, dtype=torch.float64)[None, :]

    def poly(t: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [(0.1 * (k + 1)) * (t / 10.0) ** k for k in range(degree + 1)]
        ).sum(dim=0)

    pulled = stream.pull((poly(x) + 0 * y)[None, None])[0]
    margin = 40
    for q, (ex, _) in enumerate(links.tolist()):
        expected = poly(x - n * ex) + 0 * y
        assert torch.allclose(
            pulled[q, margin:-margin], expected[margin:-margin], rtol=1e-8, atol=1e-8
        ), (q, n, degree)


@pytest.mark.parametrize(("kernel", "degree"), SPLINES)
def test_the_spectral_prefilter_is_the_truncated_filter_it_replaces(
    kernel: str, degree: int
) -> None:
    """
    The prefilter is applied in the Fourier domain, which is the filter itself on a
    periodic field; the taps of `BSplineKernel.prefilter` are that filter cut where they
    fall below its tolerance, so the two agree to it.

    On a grid that is not square and has no power of two among its sides, along every
    link of the lattice.
    """
    stream, links = stream_of(1.3, kernel, grid="[64,48]")
    taps = stream.kernel.prefilter
    generator = torch.Generator().manual_seed(0)
    field = torch.randn(
        1, links.shape[0], 64, 48, generator=generator, dtype=torch.float64
    )

    filtered = stream.link_coefficients(field)

    for q, (ex, ey) in enumerate(links.tolist()):
        expected = sum(
            weight
            * torch.roll(field[:, q], shifts=(offset * ex, offset * ey), dims=(1, 2))
            for offset, weight in zip(taps.offsets, taps.weights, strict=True)
        )
        assert torch.allclose(filtered[:, q], expected, rtol=0, atol=1e-8), (q, degree)


def test_a_spline_never_reads_across_an_interface() -> None:
    """A field that is a quadratic in each layer, and jumps between them, is pulled
    exactly by every link that does not cross the interface: the cells deep in a layer
    by the spline, the cells within the filter's reach of the interface by the Lagrange
    kernel in their own layer. A coefficient filtered across the jump would carry the
    other layer into the cells near it."""
    depth = 300
    solver = fresh_solver_for(
        "testing/minimal",
        "~case.physics.forcing_term",
        f"case.discretization.spatial.grid=[{depth},6]",
        layered(Medium(1.3), Medium(2.7), depth // 2),
        "solver.interpolation={family: bspline, degree: 5}",
    )
    physics, stream = (
        acoustic_physics(solver),
        lbm_solver(solver).transport,
    )
    scatter = physics.interface_scatter
    assert scatter is not None
    assert any(tap.coefficients for tap in present(stream).taps), (
        "some cells use the spline"
    )
    x = torch.arange(depth, dtype=torch.float64)
    upper = x < depth // 2

    def quadratic(t: torch.Tensor, layer: torch.Tensor) -> torch.Tensor:
        return torch.where(
            layer, 1.0 + 0.01 * t - 1e-4 * t**2, 50.0 - 0.1 * t + 1e-3 * t**2
        )

    behind, _ = present(present(stream).line_room())
    behind = behind[0, :, :, 0]
    n = present(physics.medium).links.scale[0, 0, :, 0]
    step = lbm_solver(solver).lattice.integer_links[:, 0].double()[:, None]
    departure = x[None, :] - torch.minimum(n[None, :], behind.double()) * step
    field = quadratic(x, upper)[None, None, :, None].expand(1, 1, depth, 6)
    pulled = present(stream).pull(field)[0, :, :, 0]
    expected = quadratic(departure, upper[None, :].expand_as(departure))
    crossing = torch.zeros_like(pulled, dtype=torch.bool)
    crossing[scatter.link, scatter.cell[0]] = True

    assert torch.allclose(pulled[~crossing], expected[~crossing], rtol=1e-8, atol=1e-8)


def test_the_room_of_a_link_ends_at_an_open_face() -> None:
    """``(behind, ahead)`` in whole steps: the cells before the face the link comes
    from, and before the one it goes to."""
    solver = fresh_solver_for(
        "testing/minimal",
        "~case.boundary_conditions",
        "~case.physics.forcing_term",
        "case.discretization.spatial.grid=[12,10]",
        "++case.boundary_conditions={x: {low: {type: neuman}, high: {type: neuman}}}",
    )
    stream = lbm_solver(solver).transport
    behind, ahead = present(present(stream).line_room())
    links = lbm_solver(solver).lattice.integer_links.long().tolist()
    right = links.index([1, 0])

    assert behind[0, right, :, 5].tolist() == list(range(12))
    assert ahead[0, right, :, 5].tolist() == list(range(11, -1, -1))
    up = links.index([0, 1])
    assert behind[0, up, 3, :].tolist() == list(range(10)), "and along y, also open"


def _quality_ratio(kernel: str, n: float, cells: int) -> float:
    """The quality factor of a standing wave at ``tau = 0.505`` over that of equation
    36."""
    tau = 0.505
    omega = n * SOUND_SPEED * 2.0 * math.pi / cells
    wave = standing_wave(
        cells=cells,
        tau=tau,
        steps=int(2.5 / (omega**2 * (tau - 0.5))) + 50,
        rows=6,
        link_scale=n,
        overrides=(kernel,),
    )
    return wave.quality_factor * 2 * omega * (tau - 0.5)


@pytest.mark.parametrize(("kernel", "degree"), SPLINES)
@pytest.mark.parametrize("n", [1.3, 2.7])
def test_a_spline_keeps_a_standing_wave_at_a_coarse_resolution(
    kernel: str, degree: int, n: float
) -> None:
    """
    A spline keeps a standing wave at a coarse resolution.

    Fourteen cells to a wavelength at the lowest viscosity, where the interpolation's
    own damping is as large as the viscosity's: the quality factor of a spline is that
    of [@Xia2022, Eq. 36] within the lattice's own error, 6 % for the quintic and 10 %
    for the cubic.
    """
    assert _quality_ratio(kernel, n, 14) == pytest.approx(
        1.0, rel=0.06 if degree == 5 else 0.1
    )


@pytest.mark.parametrize(
    ("n", "cells", "kept"),
    [(1.3, 14, 0.52), (2.7, 14, 0.80), (1.3, 10, 0.37)],
)
def test_the_lagrange_cubic_loses_the_quality_factor_at_a_coarse_resolution(
    n: float, cells: int, kept: float
) -> None:
    """
    The Lagrange cubic loses the quality factor at a coarse resolution.

    The same standing waves with the Lagrange cubic kernel keep only about half the
    quality factor of [@Xia2022, Eq. 36] at 14 cells for ``n = 1.3``, 80 % for ``n = 2.7``
    and 37 % at 10 cells (``docs/kinetic-theory/acoustic.qmd``): the reason for the
    splines.
    """
    ratio = _quality_ratio(
        "solver.interpolation={family: lagrange, degree: 3}", n, cells
    )

    assert ratio == pytest.approx(kept, abs=0.01)
