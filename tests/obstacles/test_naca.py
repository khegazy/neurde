# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The analytic NACA sections (`neurde/obstacles/naca.py`) against what their reports state.

The oracles are the boundary conditions that Ladson et al. print for each family, thin-
airfoil theory for the camber lines, and exact integrals. None of them reads a neurde
function.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from neurde.obstacles.naca import (
    FOUR_DIGIT_COEFFICIENTS,
    THREE_DIGIT_REFLEX_TABLE,
    THREE_DIGIT_TABLE,
    AirfoilSection,
    FourDigitThickness,
    ModifiedFourDigitThickness,
    NoCamber,
    ThreeDigitCamber,
    TwoDigitCamber,
    parse_designation,
)

F64 = torch.float64
CPU = torch.device("cpu")


def stations(n: int = 20001) -> torch.Tensor:
    return torch.linspace(0.0, 1.0, n, dtype=F64)


def value(form_values: torch.Tensor, x: torch.Tensor, at: float) -> float:
    """The entry of *form_values* at the station nearest to *at*."""
    return float(form_values[int(torch.argmin((x - at).abs()))])


def derivatives(function, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The first and the second derivative of ``function`` at *x*, by autograd."""
    x = x.clone().requires_grad_(True)
    (first,) = torch.autograd.grad(function(x).sum(), x, create_graph=True)
    (second,) = torch.autograd.grad(first.sum(), x)
    return first.detach(), second.detach()


def shoelace(outline: torch.Tensor) -> torch.Tensor:
    xs, ys = outline[:, 0], outline[:, 1]
    return 0.5 * (xs * ys.roll(-1) - xs.roll(-1) * ys).sum()


def thin_airfoil(camber, n: int = 40001) -> tuple[float, float]:
    """
    The lift coefficient at the ideal angle and the moment about the quarter chord.

    Glauert's expansion of the loading in ``x = (1 - cos t) / 2`` gives the lift
    ``2 int s cos t dt`` and the moment ``(pi / 4) (A2 - A1)``. ``s`` is the camber slope,
    and ``A1`` and ``A2`` are the first two Fourier coefficients of ``s`` in ``cos(n t)``.
    """
    theta = torch.linspace(0.0, math.pi, n, dtype=F64)
    s = camber.slope(0.5 * (1.0 - torch.cos(theta)))
    weight = torch.full_like(theta, float(theta[1] - theta[0]))
    weight[0] = weight[-1] = weight[0] / 2
    a1 = 2 / math.pi * float((s * torch.cos(theta) * weight).sum())
    a2 = 2 / math.pi * float((s * torch.cos(2 * theta) * weight).sum())
    return math.pi * a1, math.pi / 4 * (a2 - a1)


# ---------------------------------------------------------------- the 4-digit thickness


def test_the_published_constants_meet_the_stated_conditions_of_the_20_percent_section() -> (
    None
):
    """Maximum 0.1 at x = 0.3, edge half thickness 0.002 with slope 0.234, nose
    0.078."""
    form = FourDigitThickness(0.20)
    x = torch.tensor([0.1, 0.3, 1.0], dtype=F64)
    y = form.half_thickness(x)
    slope, _ = derivatives(form.half_thickness, torch.tensor([0.3, 1.0], dtype=F64))

    assert float(y[1]) == pytest.approx(0.10, abs=1e-4)
    assert float(slope[0]) == pytest.approx(0.0, abs=1e-3)
    assert float(y[2]) == pytest.approx(0.002, abs=3e-4)
    assert float(slope[1]) == pytest.approx(-0.234, abs=1e-3)
    assert float(y[0]) == pytest.approx(0.078, abs=1e-4)


def test_the_constants_agree_with_the_solution_of_the_five_conditions() -> None:
    """The report says the constants meet the conditions very closely, not exactly."""

    def row(x: float) -> list[float]:
        return [x**0.5, x, x**2, x**3, x**4]

    def drow(x: float) -> list[float]:
        return [0.5 * x**-0.5, 1.0, 2 * x, 3 * x**2, 4 * x**3]

    system = np.array([row(0.3), drow(0.3), row(1.0), drow(1.0), row(0.1)])
    solved = np.linalg.solve(system, [0.10, 0.0, 0.002, -0.234, 0.078])
    published = (*FOUR_DIGIT_COEFFICIENTS, -0.1015)

    np.testing.assert_allclose(solved, published, atol=2.5e-3)


def test_the_0012_section_has_the_known_half_thickness_and_open_edge() -> None:
    x = stations()
    y = FourDigitThickness(0.12).half_thickness(x)

    assert float(y.max()) == pytest.approx(0.06, abs=5e-5)
    assert float(x[int(y.argmax())]) == pytest.approx(0.30, abs=2e-3)
    assert float(y[-1]) == pytest.approx(0.00126, abs=1e-12)


def test_a_closed_trailing_edge_has_no_thickness_at_the_edge() -> None:
    y = FourDigitThickness(0.12, closed_trailing_edge=True).half_thickness(stations())

    assert float(y[-1]) == pytest.approx(0.0, abs=1e-15)
    assert float(y[0]) == 0.0


@pytest.mark.parametrize(
    "form",
    [FourDigitThickness(0.12), ModifiedFourDigitThickness(0.12, 0.3, 6.0)],
    ids=["4-digit", "0012-63"],
)
def test_the_nose_radius_is_half_the_square_of_the_root_coefficient(form) -> None:
    """``R = a0^2 / 2`` at the leading edge [the appendix of the report]."""
    first, second = derivatives(form.half_thickness, torch.tensor([1e-12], dtype=F64))
    radius = (1 + first**2) ** 1.5 / second.abs()

    assert float(radius) == pytest.approx(0.2969**2 / 2 * 0.6**2, rel=1e-5)


@pytest.mark.parametrize("closed", [False, True])
def test_the_outline_area_is_the_integral_of_twice_the_half_thickness(closed) -> None:
    a0, a1, a2, a3 = FOUR_DIGIT_COEFFICIENTS
    a4 = -(a0 + a1 + a2 + a3) if closed else -0.1015
    exact = 2 * 5 * 0.12 * (a0 * 2 / 3 + a1 / 2 + a2 / 3 + a3 / 4 + a4 / 5)

    outline = parse_designation("0012", closed_trailing_edge=closed).polygon(
        4000, dtype=F64, device=CPU
    )

    assert abs(float(shoelace(outline)) - exact) / exact < 5e-7


# ---------------------------------------------------------------- the modified thickness


@pytest.mark.parametrize("position", [0.2, 0.3, 0.4, 0.5, 0.6])
def test_the_modified_form_peaks_at_half_its_thickness_where_it_is_asked(
    position,
) -> None:
    x = stations()
    y = ModifiedFourDigitThickness(0.12, position, 6.0).half_thickness(x)

    assert float(y.max()) == pytest.approx(0.06, abs=1e-9)
    assert float(x[int(y.argmax())]) == pytest.approx(position, abs=1e-4)


@pytest.mark.parametrize("position", [0.2, 0.3, 0.4, 0.5, 0.6])
def test_the_two_cubics_of_the_modified_form_meet_with_equal_slope_and_curvature(
    position,
) -> None:
    form = ModifiedFourDigitThickness(0.12, position, 6.0)
    h = 1e-5
    below, above = (
        torch.tensor([position - h], dtype=F64),
        torch.tensor([position + h], dtype=F64),
    )

    (d1_below, d2_below), (d1_above, d2_above) = (
        derivatives(form.half_thickness, below),
        derivatives(form.half_thickness, above),
    )

    assert float(d1_above - d1_below) == pytest.approx(0.0, abs=1e-4)
    assert float(d2_above - d2_below) == pytest.approx(0.0, abs=2e-3)


@pytest.mark.parametrize(
    ("position", "slope"), [(0.2, 0.200), (0.4, 0.315), (0.6, 0.700)]
)
def test_the_modified_form_ends_with_the_tabulated_edge_slope(position, slope) -> None:
    form = ModifiedFourDigitThickness(0.20, position, 6.0)
    first, _ = derivatives(form.half_thickness, torch.tensor([1.0], dtype=F64))
    edge = form.half_thickness(torch.tensor([1.0], dtype=F64))

    assert float(first) == pytest.approx(-slope, abs=1e-9)
    assert float(edge) == pytest.approx(0.002, abs=1e-12)


@pytest.mark.parametrize("index", [0.0, 3.0, 4.0, 6.0])
@pytest.mark.parametrize("position", [0.2, 0.3, 0.4, 0.5, 0.6])
def test_the_modified_form_never_reverses_its_curvature(position, index) -> None:
    """The edge slopes of the table were chosen for that [the report]."""
    form = ModifiedFourDigitThickness(0.12, position, index)
    _, second = derivatives(form.half_thickness, stations()[1:-1])

    assert float(second.max()) < 0.0


def test_the_nose_index_scales_the_nose_radius_by_its_square() -> None:
    x = torch.tensor([1e-12], dtype=F64)
    radius = {}
    for index in (3.0, 6.0):
        first, second = derivatives(
            ModifiedFourDigitThickness(0.12, 0.4, index).half_thickness, x
        )
        radius[index] = float((1 + first**2) ** 1.5 / second.abs())

    assert radius[3.0] / radius[6.0] == pytest.approx(0.25, rel=1e-4)


def test_index_9_gives_three_times_the_radius_of_index_6() -> None:
    x = torch.tensor([1e-12], dtype=F64)
    radius = {}
    for index in (6.0, 9.0):
        first, second = derivatives(
            ModifiedFourDigitThickness(0.12, 0.4, index).half_thickness, x
        )
        radius[index] = float((1 + first**2) ** 1.5 / second.abs())

    assert radius[9.0] / radius[6.0] == pytest.approx(3.0, rel=1e-4)


def test_the_modified_form_of_the_4_digit_nose_and_position_stays_near_the_4_digit_form() -> (
    None
):
    """0012-63 has the 4-digit nose, the 4-digit maximum and the 4-digit edge slope."""
    x = stations()

    difference = (
        ModifiedFourDigitThickness(0.12, 0.3, 6.0).half_thickness(x)
        - FourDigitThickness(0.12).half_thickness(x)
    ).abs()

    assert float(difference.max()) < 2e-3
    assert float(difference.max()) > 1e-4


def test_a_closed_modified_edge_has_no_thickness_at_the_edge() -> None:
    y = ModifiedFourDigitThickness(
        0.12, 0.4, 6.0, closed_trailing_edge=True
    ).half_thickness(stations())

    assert float(y[-1]) == pytest.approx(0.0, abs=1e-15)
    assert float(y.max()) == pytest.approx(0.06, abs=1e-9)


@pytest.mark.parametrize("position", [0.25, 0.35, 0.45, 0.55])
def test_a_position_between_table_entries_gives_a_sound_form(position) -> None:
    x = stations()
    y = ModifiedFourDigitThickness(0.12, position, 6.0).half_thickness(x)
    _, second = derivatives(
        ModifiedFourDigitThickness(0.12, position, 6.0).half_thickness, x[1:-1]
    )

    assert float(x[int(y.argmax())]) == pytest.approx(position, abs=1e-4)
    assert float(second.max()) < 0.0


# ---------------------------------------------------------------- camber lines


def test_a_symmetric_section_has_no_camber() -> None:
    x = stations(11)

    assert float(NoCamber().ordinate(x).abs().max()) == 0.0
    assert float(NoCamber().slope(x).abs().max()) == 0.0


@pytest.mark.parametrize(
    ("maximum", "position"), [(0.02, 0.4), (0.04, 0.2), (0.06, 0.7)]
)
def test_the_two_parabolas_meet_at_the_maximum_with_a_flat_slope(
    maximum, position
) -> None:
    camber = TwoDigitCamber(maximum, position)
    x = torch.tensor([0.0, position, 1.0], dtype=F64)
    near = torch.tensor([position - 1e-9, position + 1e-9], dtype=F64)

    ordinate = camber.ordinate(x)
    slope = camber.slope(near)

    assert float(ordinate[0]) == 0.0
    assert float(ordinate[1]) == pytest.approx(maximum, abs=1e-15)
    assert float(ordinate[2]) == pytest.approx(0.0, abs=1e-15)
    assert float(slope.abs().max()) < 1e-6


@pytest.mark.parametrize(
    "camber",
    [
        TwoDigitCamber(0.04, 0.3),
        ThreeDigitCamber(0.3, 3),
        ThreeDigitCamber(0.3, 4, reflex=True),
    ],
    ids=["2-digit", "230", "241"],
)
def test_the_slope_of_a_camber_line_is_the_derivative_of_its_ordinate(camber) -> None:
    x = torch.linspace(0.01, 0.99, 197, dtype=F64)
    h = 1e-6

    difference = (camber.ordinate(x + h) - camber.ordinate(x - h)) / (
        2 * h
    ) - camber.slope(x)

    assert float(difference.abs().max()) < 1e-6


@pytest.mark.parametrize("digit", sorted(THREE_DIGIT_TABLE))
def test_a_3_digit_line_peaks_where_its_second_digit_says(digit) -> None:
    """``P / 20`` of the chord, to the rounding of the table."""
    camber = ThreeDigitCamber(0.3, digit)
    x = stations(200001)
    slope = camber.slope(x)
    peak = x[int(torch.argmin(slope.abs()[: int(0.5 * len(x))]))]

    assert float(peak) == pytest.approx(digit / 20, abs=3e-4)


@pytest.mark.parametrize("digit", sorted(THREE_DIGIT_TABLE))
def test_a_3_digit_line_has_a_design_lift_of_0_3_by_thin_airfoil_theory(digit) -> None:
    """Within 3 percent for the forward lines and 0.1 percent for 230, 240 and 250."""
    lift, moment = thin_airfoil(ThreeDigitCamber(0.3, digit))

    assert lift == pytest.approx(0.3, rel=0.03 if digit < 3 else 1e-3)
    assert moment < -3e-3


@pytest.mark.parametrize("digit", sorted(THREE_DIGIT_REFLEX_TABLE))
def test_a_reflex_line_has_no_pitching_moment_about_the_quarter_chord(digit) -> None:
    lift, moment = thin_airfoil(ThreeDigitCamber(0.3, digit, reflex=True))

    assert lift == pytest.approx(0.3, rel=0.02)
    assert abs(moment) < 2e-3


@pytest.mark.parametrize("digit", sorted(THREE_DIGIT_REFLEX_TABLE))
def test_the_reflex_ratio_of_the_table_follows_the_equation_of_the_report(
    digit,
) -> None:
    """``k2/k1 = (3 (r - m)^2 - r^3) / (1 - r)^3`` with ``m = P / 20``."""
    r, _, ratio = THREE_DIGIT_REFLEX_TABLE[digit]
    m = digit / 20

    assert ratio == pytest.approx((3 * (r - m) ** 2 - r**3) / (1 - r) ** 3, rel=1e-3)


def test_the_camber_of_a_3_digit_line_scales_with_the_design_lift() -> None:
    x = stations(101)

    base = ThreeDigitCamber(0.3, 3).ordinate(x)
    doubled = ThreeDigitCamber(0.6, 3).ordinate(x)

    torch.testing.assert_close(doubled, 2 * base, rtol=1e-12, atol=1e-15)


def test_a_3_digit_line_starts_and_ends_on_the_chord() -> None:
    ends = torch.tensor([0.0, 1.0], dtype=F64)
    for camber in (ThreeDigitCamber(0.3, 2), ThreeDigitCamber(0.3, 2, reflex=True)):
        assert float(camber.ordinate(ends).abs().max()) < 1e-15


@pytest.mark.parametrize(("digit", "reflex"), [(0, False), (6, False), (1, True)])
def test_a_position_digit_without_a_table_entry_is_refused(digit, reflex) -> None:
    with pytest.raises(ValueError, match="position digits"):
        ThreeDigitCamber(0.3, digit, reflex=reflex)


# ---------------------------------------------------------------- the outline


def test_the_outline_of_a_symmetric_section_is_symmetric_and_counter_clockwise() -> (
    None
):
    outline = parse_designation("0012").polygon(401, dtype=F64, device=CPU)
    n = 401

    assert outline.shape == (2 * n - 1, 2)
    assert float(shoelace(outline)) > 0.0
    assert outline[0].tolist() == [0.0, 0.0]
    lower, upper = outline[1:n], outline[n:].flip(0)
    torch.testing.assert_close(lower[:, 1], -upper[:, 1])
    torch.testing.assert_close(lower[:, 0], upper[:, 0])
    assert float(outline[1, 1]) < 0.0


def test_the_stations_cluster_at_the_nose_and_at_the_edge() -> None:
    outline = parse_designation("0012").polygon(101, dtype=F64, device=CPU)
    along = outline[:101, 0]

    spacing = torch.diff(along)
    assert float(spacing[0]) < float(spacing[50]) / 50
    assert float(spacing[-1]) < float(spacing[50]) / 50


def test_a_cambered_section_lies_on_the_camber_line_between_its_surfaces() -> None:
    section = parse_designation("2412")
    x = stations(5)

    upper, lower = section.surfaces(x)
    middle = 0.5 * (upper + lower)

    torch.testing.assert_close(
        middle[:, 1], section.camber.ordinate(x), atol=1e-15, rtol=0
    )


def test_the_cambered_nose_extends_ahead_of_the_leading_edge_on_the_upper_surface() -> (
    None
):
    """The offset along the normal moves an upper point forward where the camber slopes
    up."""
    upper, lower = parse_designation("2412").surfaces(torch.tensor([1e-6], dtype=F64))

    assert float(upper[0, 0]) < 0.0
    assert float(lower[0, 0]) > 0.0


def test_the_outline_is_differentiable_in_the_thickness_ratio() -> None:
    thickness = torch.tensor(0.12, dtype=F64, requires_grad=True)
    outline = AirfoilSection(FourDigitThickness(thickness), NoCamber()).polygon(
        2000, dtype=F64, device=CPU
    )

    area = shoelace(outline)
    (gradient,) = torch.autograd.grad(area, thickness)

    assert float(gradient) == pytest.approx(float(area) / 0.12, rel=1e-9)


def test_the_modified_outline_is_differentiable_in_its_position_and_thickness() -> None:
    position = torch.tensor(0.45, dtype=F64, requires_grad=True)
    thickness = torch.tensor(0.12, dtype=F64, requires_grad=True)
    section = AirfoilSection(
        ModifiedFourDigitThickness(thickness, position, 6.0), NoCamber()
    )

    area = shoelace(section.polygon(400, dtype=F64, device=CPU))
    d_position, d_thickness = torch.autograd.grad(area, [position, thickness])

    assert torch.isfinite(d_position)
    assert float(d_position) != 0.0
    assert float(d_thickness) == pytest.approx(float(area) / 0.12, rel=1e-9)


def test_a_single_precision_input_gives_a_single_precision_outline() -> None:
    outline = parse_designation("2412").polygon(50, dtype=torch.float32, device=CPU)

    assert outline.dtype == torch.float32
    assert bool(torch.isfinite(outline).all())


def test_a_stations_count_below_two_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 2 stations"):
        parse_designation("0012").polygon(1, dtype=F64, device=CPU)


# ---------------------------------------------------------------- designations


@pytest.mark.parametrize(
    ("code", "thickness", "camber"),
    [
        ("0012", FourDigitThickness, NoCamber),
        ("2412", FourDigitThickness, TwoDigitCamber),
        ("23012", FourDigitThickness, ThreeDigitCamber),
        ("23112", FourDigitThickness, ThreeDigitCamber),
        ("0012-64", ModifiedFourDigitThickness, NoCamber),
        ("2412-34", ModifiedFourDigitThickness, TwoDigitCamber),
        ("23012-45", ModifiedFourDigitThickness, ThreeDigitCamber),
    ],
)
def test_a_designation_selects_its_thickness_form_and_camber_line(
    code, thickness, camber
) -> None:
    section = parse_designation(code)

    assert type(section.thickness) is thickness
    assert type(section.camber) is camber


def test_the_digits_of_a_designation_are_the_parameters_of_its_section() -> None:
    four = parse_designation("2412")
    five = parse_designation("23112")
    modified = parse_designation("0009-63")

    assert four.camber == TwoDigitCamber(0.02, 0.4)
    assert four.thickness == FourDigitThickness(0.12)
    assert five.camber == ThreeDigitCamber(0.3, 3, reflex=True)
    assert five.thickness == FourDigitThickness(0.12)
    assert modified.thickness == ModifiedFourDigitThickness(0.09, 0.3, 6.0)


def test_the_design_lift_digit_is_fifteen_hundredths_of_a_unit() -> None:
    assert parse_designation("43012").camber == ThreeDigitCamber(0.6, 3)


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("012", "4-digit or 5-digit"),
        ("001234", "4-digit or 5-digit"),
        ("00x2", "4-digit designation"),
        ("2012", "both zero or both positive"),
        ("0412", "both zero or both positive"),
        ("0000", "thickness is zero"),
        ("00012", "design lift digit"),
        ("23212", "third digit is 0 or 1"),
        ("26012", "position digits"),
        ("21112", "position digits"),
        ("0012-6", "4-digit designation"),
        ("0012-61", "max_position"),
        ("0012-6x", "4-digit designation"),
    ],
)
def test_an_invalid_designation_is_refused_with_its_reason(code, message) -> None:
    with pytest.raises(ValueError, match=message):
        parse_designation(code)


def test_a_thickness_outside_the_unit_interval_is_refused() -> None:
    with pytest.raises(ValueError, match="thickness"):
        FourDigitThickness(1.5)
    with pytest.raises(ValueError, match="nose_index"):
        ModifiedFourDigitThickness(0.12, 0.3, 10.0)
    with pytest.raises(ValueError, match="position"):
        TwoDigitCamber(0.02, 1.0)


# ---------------------------------------------------------------- the thickness override


def test_a_thickness_replaces_the_digits_and_keeps_the_camber_line() -> None:
    section = parse_designation("2412", thickness=0.15)

    assert section.thickness == FourDigitThickness(0.15)
    assert section.camber == TwoDigitCamber(0.02, 0.4)


def test_a_thickness_replaces_the_digits_of_a_modified_section() -> None:
    section = parse_designation("23012-64", thickness=0.09)

    assert section.thickness == ModifiedFourDigitThickness(0.09, 0.4, 6.0)
    assert section.camber == ThreeDigitCamber(0.3, 3)


def test_the_thickness_digits_may_be_zero_when_a_thickness_is_given() -> None:
    section = parse_designation("2400", thickness=0.12)

    assert section.thickness == FourDigitThickness(0.12)


def test_the_area_is_linear_in_the_thickness_whatever_the_digits() -> None:
    """The area of the outline is ``t`` times a constant of the thickness form."""
    areas = []
    for ratio in (0.06, 0.12, 0.18):
        outline = parse_designation("0012", thickness=ratio).polygon(
            2000, dtype=F64, device=CPU
        )
        areas.append(float(shoelace(outline)) / ratio)

    assert areas[0] == pytest.approx(areas[1], rel=1e-12)
    assert areas[2] == pytest.approx(areas[1], rel=1e-12)
    assert areas[1] == pytest.approx(0.08221 / 0.12, rel=1e-5)


def test_a_thickness_outside_the_unit_interval_is_refused_by_the_parser() -> None:
    with pytest.raises(ValueError, match="thickness"):
        parse_designation("0012", thickness=1.5)
