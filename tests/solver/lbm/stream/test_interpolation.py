# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/lbm/stream/interpolation.py`: a fractional shift of a field is a weighted
sum of integer shifts, and the kernel that picks the weights decides how much of a wave
is left after the many shifts of a rollout.

A kernel is checked against what an interpolant of degree ``p`` must do: reproduce
polynomials of degree ``p`` exactly, be off by ``O(h**(p + 1))`` on a smooth field, damp
a Fourier mode by its closed-form response (the upwind factor for the linear kernel, the
cardinal-spline response for the cubic B-spline), and keep a wave after a long travel.
None of these reads the weights back.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.config.components.solver import InterpolationKernelConfig
from neurde.constants import SPLINE_PREFILTER_TOLERANCE
from neurde.context.numeric import Numeric
from neurde.solver.lbm.stream.interpolation import (
    BSplineKernel,
    InterpolationKernel,
    LagrangeKernel,
    Taps,
    kernel_from_config,
    shifted,
)

DEGREES = [1, 2, 3, 4, 5]
SHIFTS = [0.0, 0.1, 0.25, 0.5, 0.9]
KERNELS = [
    *(pytest.param(LagrangeKernel(d), id=f"lagrange{d}") for d in DEGREES),
    *(pytest.param(BSplineKernel(d), id=f"bspline{d}") for d in (3, 5)),
]
SPLINES = [pytest.param(BSplineKernel(d), id=f"bspline{d}") for d in (3, 5)]


@pytest.mark.parametrize(
    ("degree", "offsets"),
    [
        (1, (0, 1)),
        (2, (-1, 0, 1)),
        (3, (-1, 0, 1, 2)),
        (4, (-2, -1, 0, 1, 2)),
        (5, (-2, -1, 0, 1, 2, 3)),
    ],
)
def test_the_stencil_has_degree_plus_one_nodes_around_the_cell_that_holds_alpha(
    degree: int, offsets: tuple[int, ...]
) -> None:
    assert LagrangeKernel(degree).offsets == offsets


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("shift", [*SHIFTS, -0.3, 1.7, -2.4])
def test_the_weights_of_every_shift_sum_to_one(
    kernel: InterpolationKernel, shift: float
) -> None:
    """The identity a uniform shift's mass conservation rests on."""
    assert sum(kernel.taps(shift).weights) == pytest.approx(1.0, abs=1e-14)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("shift", [0, 1, -1, 3])
def test_an_integer_shift_is_a_single_tap(
    kernel: InterpolationKernel, shift: int
) -> None:
    """Interpolation at a node is the node: the plain streaming of an integer set. A
    spline would otherwise pay for its prefilter to undo its own evaluation."""
    assert kernel.taps(float(shift)) == Taps((shift,), (1.0,))


def test_the_linear_kernel_blends_the_two_nodes_that_straddle_the_departure_point() -> (
    None
):
    taps = LagrangeKernel(1).taps(0.4)

    assert taps.offsets == (0, 1)
    assert taps.weights == pytest.approx((0.6, 0.4), abs=1e-15)


def test_a_negative_shift_interpolates_between_the_nodes_it_falls_between() -> None:
    """
    A shift of -0.3 lies between the nodes at upstream distances -1 and 0: both weights
    are positive.

    The first-order blend ``(1 - s) F[i] + s F[i - 1]`` with
    ``s = -0.3`` would instead weigh the nodes 1.3 and -0.3, an extrapolation.
    """
    taps = LagrangeKernel(1).taps(-0.3)

    assert taps.offsets == (-1, 0)
    assert taps.weights == pytest.approx((0.3, 0.7), abs=1e-15)


@pytest.mark.parametrize("degree", DEGREES)
@pytest.mark.parametrize("shift", SHIFTS[1:])
def test_a_kernel_of_degree_p_reproduces_polynomials_of_degree_p_and_no_higher(
    degree: int, shift: float
) -> None:
    """Interpolation at ``i - shift`` of samples of ``x**p`` is exact; of ``x**(p + 1)``
    it is not. The second half pins the degree: a stencil one node short still passes
    the first."""
    n = 24
    x = torch.arange(n, dtype=torch.float64)
    interior = slice(8, n - 8)
    taps = LagrangeKernel(degree).taps(shift)

    exact = shifted(x**degree, taps, dim=0, periodic=False)[interior]
    beyond = shifted(x ** (degree + 1), taps, dim=0, periodic=False)[interior]

    torch.testing.assert_close(
        exact, (x[interior] - shift) ** degree, rtol=1e-12, atol=0
    )
    assert (beyond - (x[interior] - shift) ** (degree + 1)).abs().max() > 1e-6


@pytest.mark.parametrize("kernel", KERNELS)
def test_one_shift_of_a_smooth_field_is_off_by_h_to_the_degree_plus_one(
    kernel: InterpolationKernel,
) -> None:
    """
    Doubling the resolution of ``sin(2 pi x)`` cuts the error of a fixed fractional
    shift by ``2**(degree + 1)``.

    The quintic spline is measured on a coarser pair of
    grids: by 32 points its error is already down at the 1e-9 of its prefilter.
    """

    def error(n: int) -> float:
        x = torch.arange(n, dtype=torch.float64) / n
        field = torch.sin(2 * math.pi * x)
        exact = torch.sin(2 * math.pi * (x - 0.37 / n))
        out = shifted(field, kernel.taps(0.37), dim=0, periodic=True)
        return float((out - exact).abs().max())

    n = 16 if kernel == BSplineKernel(5) else 32
    ratio = error(n) / error(2 * n)

    assert ratio == pytest.approx(2.0 ** (kernel.degree + 1), rel=0.2)


@pytest.mark.parametrize("alpha", [0.25, 0.5, 0.75])
def test_a_linear_shift_damps_a_mode_by_the_upwind_factor(alpha: float) -> None:
    """A mode ``exp(i theta j)`` through ``(1 - a) + a exp(-i theta)`` keeps
    ``sqrt(1 - 4 a (1 - a) sin(theta / 2)**2)`` of its amplitude: the loss of a
    first-order upwind scheme, which is what makes a linear kernel unusable for a wave."""
    n = 40
    theta = 2 * math.pi * 3 / n
    j = torch.arange(n, dtype=torch.float64)
    field = torch.sin(theta * j)

    out = shifted(field, LagrangeKernel(1).taps(alpha), dim=0, periodic=True)

    spectrum = torch.fft.rfft(out)[3] * 2 / n
    expected = math.sqrt(1 - 4 * alpha * (1 - alpha) * math.sin(theta / 2) ** 2)
    assert float(spectrum.abs()) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    ("kernel", "smallest", "largest"),
    [
        pytest.param(LagrangeKernel(1), 0.0, 1e-2, id="lagrange1"),
        pytest.param(LagrangeKernel(3), 0.95, 1.0, id="lagrange3"),
        pytest.param(LagrangeKernel(5), 0.999, 1.0, id="lagrange5"),
        pytest.param(BSplineKernel(3), 0.997, 1.0, id="bspline3"),
        pytest.param(BSplineKernel(5), 0.99999, 1.0, id="bspline5"),
    ],
)
def test_a_wave_that_travels_a_hundred_wavelengths_keeps_its_amplitude_only_at_high_degree(
    kernel: InterpolationKernel, smallest: float, largest: float
) -> None:
    """
    A mode of 46 points per wavelength (the 25 Hz wave of the Xia layered models)
    carried at 1.25 cells per step: 100 wavelengths is 3680 steps, each with the
    fractional part 0.25 interpolated.

    The cubic spline keeps 0.998 of it where the cubic Lagrange kernel keeps 0.978.
    """
    n = 46
    j = torch.arange(n, dtype=torch.float64)
    field = torch.sin(2 * math.pi * j / n)
    taps = kernel.taps(0.25)

    for _ in range(round(100 * n / 1.25)):
        field = shifted(field, taps, dim=0, periodic=True)

    amplitude = float(torch.fft.rfft(field)[1].abs() * 2 / n)
    assert smallest <= amplitude <= largest


@pytest.mark.parametrize("kernel", KERNELS)
def test_a_periodic_shift_conserves_the_sum_exactly(
    kernel: InterpolationKernel,
) -> None:
    generator = torch.Generator().manual_seed(kernel.degree)
    field = torch.rand(2, 3, 9, 7, generator=generator, dtype=torch.float64)

    out = shifted(field, kernel.taps(0.43), dim=2, periodic=True)

    torch.testing.assert_close(out.sum(), field.sum(), rtol=1e-13, atol=0)


@pytest.mark.parametrize("kernel", KERNELS)
def test_an_open_axis_holds_a_constant_field_and_its_edge_value(
    kernel: InterpolationKernel,
) -> None:
    """The edge is held, not wrapped: a field that is constant stays so, and a field
    whose first cell differs never sees its last."""
    taps = kernel.taps(0.43)
    constant = torch.full((1, 1, 12), 3.0, dtype=torch.float64)
    edges = constant.clone()
    edges[..., 0], edges[..., -1] = 100.0, -100.0

    torch.testing.assert_close(
        shifted(constant, taps, dim=2, periodic=False), constant, rtol=1e-14, atol=0
    )
    out = shifted(edges, taps, dim=2, periodic=False)
    assert float(out[..., 0]) > 0 > float(out[..., -1])


def _cubic_spline(t: float) -> float:
    """The cubic B-spline from its two polynomial pieces, written out."""
    t = abs(t)
    if t < 1:
        return 2 / 3 - t**2 + t**3 / 2
    return (2 - t) ** 3 / 6 if t < 2 else 0.0


@pytest.mark.parametrize("alpha", [0.25, 0.5, 0.8])
def test_a_cubic_spline_shift_has_the_cardinal_spline_response(alpha: float) -> None:
    """Interpolating a mode ``exp(i theta j)`` by the cubic spline through its samples
    multiplies it by ``sum_k B(k - alpha) exp(-i k theta) / ((4 + 2 cos theta) / 6)``:
    the spline's evaluation taps over its sampled symbol. Amplitude and phase of the
    shifted mode are compared with that, to the prefilter's truncation."""
    n = 40
    mode = 3
    theta = 2 * math.pi * mode / n
    j = torch.arange(n, dtype=torch.float64)

    out = shifted(
        torch.sin(theta * j), BSplineKernel(3).taps(alpha), dim=0, periodic=True
    )

    response = sum(
        _cubic_spline(k - alpha) * complex(math.cos(k * theta), -math.sin(k * theta))
        for k in range(-3, 5)
    ) / ((4 + 2 * math.cos(theta)) / 6)
    measured = complex(torch.fft.rfft(out)[mode]) * 2 / n * 1j
    assert abs(measured) == pytest.approx(abs(response), rel=1e-8)
    assert math.atan2(measured.imag, measured.real) == pytest.approx(
        math.atan2(response.imag, response.real), abs=1e-8
    )


@pytest.mark.parametrize("kernel", SPLINES)
@pytest.mark.parametrize("shift", SHIFTS[1:])
def test_a_spline_reproduces_polynomials_of_its_degree_away_from_the_edges(
    kernel: BSplineKernel, shift: float
) -> None:
    """The prefilter reaches 18 or 28 cells, so the polynomial is checked well inside a
    long field."""
    n = 160
    x = torch.arange(n, dtype=torch.float64) / 40
    interior = slice(60, n - 60)

    out = shifted(x**kernel.degree, kernel.taps(shift), dim=0, periodic=False)

    torch.testing.assert_close(
        out[interior],
        (x[interior] - shift / 40) ** kernel.degree,
        rtol=1e-8,
        atol=1e-8,
    )


def _numeric(dtype: torch.dtype) -> Numeric:
    return Numeric(dtype=dtype, device=torch.device("cpu"))


@pytest.mark.parametrize("degree", [3, 5])
def test_a_float32_run_keeps_fewer_prefilter_taps_than_a_float64_one(
    degree: int,
) -> None:
    """The prefilter is cut at the run's machine epsilon when that is coarser than
    `SPLINE_PREFILTER_TOLERANCE`: taps below a float32 roundoff change no result."""
    config = InterpolationKernelConfig(family="bspline", degree=degree)

    double = kernel_from_config(config, _numeric(torch.float64))
    single = kernel_from_config(config, _numeric(torch.float32))

    assert double == BSplineKernel(degree, SPLINE_PREFILTER_TOLERANCE)
    assert len(single.taps(0.25).offsets) <= 0.8 * len(double.taps(0.25).offsets)


def test_the_float32_prefilter_is_accurate_to_float32() -> None:
    """Cutting the prefilter at a float32 epsilon moves a float32 field by less than a
    few of its roundoffs from the float64 kernel's result."""
    config = InterpolationKernelConfig(family="bspline", degree=3)
    n = 64
    x = torch.arange(n, dtype=torch.float64) / n
    field = torch.sin(2 * math.pi * x)

    exact = shifted(
        field,
        kernel_from_config(config, _numeric(torch.float64)).taps(0.37),
        dim=0,
        periodic=True,
    )
    single = shifted(
        field.to(torch.float32),
        kernel_from_config(config, _numeric(torch.float32)).taps(0.37),
        dim=0,
        periodic=True,
    )

    assert float((single.double() - exact).abs().max()) < 5e-7


def test_a_lagrange_kernel_does_not_depend_on_the_precision() -> None:
    config = InterpolationKernelConfig(degree=3)

    assert kernel_from_config(config, _numeric(torch.float32)) == kernel_from_config(
        config, _numeric(torch.float64)
    )
