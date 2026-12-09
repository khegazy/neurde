# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The colour-range rules: `neurde/viz/figures/scale.py`."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest
from hypothesis import given, settings
from neurde.viz.figures.scale import (
    DIVERGING_CMAP,
    HIGH_PERCENTILE,
    LOW_PERCENTILE,
    SEQUENTIAL_CMAP,
    auto_y_scale,
    data_limits,
    fixed,
    is_positive,
    is_signed,
    line_limits,
    min_max_range,
    padded_limits,
    percentile_range,
    resolve_signed,
    scale_for,
    straddles_zero,
    symlog,
    symlog_inverse,
    symlog_threshold,
    widen_empty_range,
)
from neurde.viz.figures.spec import SYMLOG_LINSCALE
from tests.support import strategies as st_k

RAMP = np.arange(101, dtype=np.float64)


def test_a_percentile_range_spans_the_given_percentiles_of_the_pooled_arrays() -> None:
    scale = percentile_range([RAMP[:50], RAMP[50:]], 1, 99, symmetric=False, cmap="m")

    assert (scale.vmin, scale.vmax) == pytest.approx((1.0, 99.0))
    assert scale.cmap == "m"


def test_a_symmetric_percentile_range_is_the_percentile_of_the_magnitudes() -> None:
    values = np.concatenate([-RAMP, [5.0]])

    scale = percentile_range([values], 1, 99, symmetric=True, cmap="m")

    bound = np.percentile(np.abs(values), 99)
    assert (scale.vmin, scale.vmax) == pytest.approx((-bound, bound))


def test_a_percentile_range_ignores_values_that_are_not_finite() -> None:
    values = np.concatenate([RAMP, [np.nan, np.inf, -np.inf]])

    scale = percentile_range([values], 1, 99, symmetric=False, cmap="m")

    assert (scale.vmin, scale.vmax) == pytest.approx((1.0, 99.0))


@pytest.mark.parametrize(
    ("symmetric", "value", "expected"),
    [
        pytest.param(False, 3.0, (3.0, 4.0), id="one-sided"),
        pytest.param(True, 0.0, (-1.0, 1.0), id="symmetric"),
    ],
)
def test_a_percentile_range_that_spans_nothing_is_widened(
    symmetric: bool, value: float, expected: tuple[float, float]
) -> None:
    scale = percentile_range([np.full(5, value)], 1, 99, symmetric=symmetric, cmap="m")

    assert (scale.vmin, scale.vmax) == expected


def test_a_min_max_range_is_the_raw_extent_of_the_pooled_arrays() -> None:
    scale = min_max_range(
        [np.array([2.0, 9.0]), np.array([-4.0])], symmetric=False, cmap="m"
    )

    assert (scale.vmin, scale.vmax) == (-4.0, 9.0)


def test_a_symmetric_min_max_range_is_the_largest_magnitude() -> None:
    scale = min_max_range([np.array([2.0, -9.0, 4.0])], symmetric=True, cmap="m")

    assert (scale.vmin, scale.vmax) == (-9.0, 9.0)


def test_a_constant_array_gets_a_min_max_range_of_plus_minus_1e_12() -> None:
    scale = min_max_range([np.full(4, 5.0)], symmetric=False, cmap="m")

    assert (scale.vmin, scale.vmax) == pytest.approx(
        (5.0 - 1e-12, 5.0 + 1e-12), abs=1e-14
    )


@pytest.mark.parametrize(
    ("symmetric", "expected"),
    [
        pytest.param(False, (0.0, 1.0), id="one-sided"),
        pytest.param(True, (-1.0, 1.0), id="symmetric"),
    ],
)
def test_an_array_with_no_finite_value_gets_a_unit_range(
    symmetric: bool, expected: tuple[float, float]
) -> None:
    assert data_limits([np.array([np.nan, np.inf])], symmetric=symmetric) == expected


@pytest.mark.parametrize(
    ("field", "signed"),
    [
        pytest.param("velocity", True, id="velocity"),
        pytest.param("momentum_density", True, id="momentum_density"),
        pytest.param("magnetic_field", True, id="magnetic_field"),
        pytest.param("vorticity", True, id="vorticity"),
        pytest.param("density", False, id="density"),
        pytest.param("height", False, id="height"),
        pytest.param("pressure", False, id="pressure"),
        pytest.param("temperature", False, id="temperature"),
        pytest.param("specific_energy", False, id="specific_energy"),
        pytest.param("a_field_nobody_named", None, id="unknown"),
    ],
)
def test_a_field_is_signed_positive_or_unknown_as_the_table_says(
    field: str, signed: bool | None
) -> None:
    assert is_signed(field) is signed


def test_only_the_positive_fields_may_take_a_log_like_axis() -> None:
    assert is_positive("pressure")
    assert not is_positive("velocity")
    assert not is_positive("a_field_nobody_named")


@pytest.mark.parametrize(
    "field", ["velocity", "vorticity", "density", "a_field_nobody_named"]
)
def test_a_gradient_magnitude_is_positive_whatever_its_field_means(field: str) -> None:
    assert is_signed(field, "gradient_magnitude") is False
    assert is_positive(field, "gradient_magnitude")


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        pytest.param(-1.0, 1.0, True, id="both-sides"),
        pytest.param(-0.1, 1.0, True, id="smaller-side-at-the-fraction"),
        pytest.param(-0.09, 1.0, False, id="small-undershoot"),
        pytest.param(-1.0, 0.09, False, id="small-overshoot"),
        pytest.param(0.0, 1.0, False, id="starts-at-zero"),
        pytest.param(-3.0, -1.0, False, id="all-negative"),
    ],
)
def test_data_straddle_zero_decisively_when_both_sides_are_a_tenth_of_each_other(
    low: float, high: float, expected: bool
) -> None:
    assert straddles_zero(low, high) is expected


@pytest.mark.parametrize("signed", [True, False])
def test_a_known_meaning_does_not_look_at_the_data(signed: bool) -> None:
    both_sides, one_side = np.array([-5.0, 5.0]), np.array([1.0, 2.0])

    assert resolve_signed(signed, [both_sides]) is signed
    assert resolve_signed(signed, [one_side]) is signed


def test_an_unknown_meaning_is_decided_by_whether_the_data_straddle_zero() -> None:
    assert resolve_signed(None, [np.array([-5.0, 5.0])])
    assert not resolve_signed(None, [np.array([1.0, 2.0])])
    assert not resolve_signed(None, [np.array([-1e-3, 2.0])])
    assert not resolve_signed(None, [np.array([np.nan])])


def test_an_unknown_meaning_is_decided_once_from_every_array_given() -> None:
    """A positive first frame alone would be sequential; the pool is not."""
    early, late = np.array([1.0, 2.0]), np.array([-2.0, 2.0])

    assert not resolve_signed(None, [early])
    assert resolve_signed(None, [early, late])
    assert scale_for(None, [early, late]).cmap == DIVERGING_CMAP


def test_a_signed_field_is_diverging_and_centred_on_zero() -> None:
    scale = scale_for(True, [np.array([2.0, -9.0, 4.0])])

    assert (scale.cmap, scale.vmin, scale.vmax) == (DIVERGING_CMAP, -9.0, 9.0)


def test_a_positive_field_is_sequential_between_its_extremes() -> None:
    scale = scale_for(False, [np.array([2.0, 9.0]), np.array([-4.0])])

    assert (scale.cmap, scale.vmin, scale.vmax) == (SEQUENTIAL_CMAP, -4.0, 9.0)


def test_the_percentile_scale_of_a_signed_field_is_the_percentile_of_the_magnitudes() -> (
    None
):
    values = np.concatenate([RAMP, -RAMP])

    scale = scale_for(True, [values], percentile=True)

    assert scale.cmap == DIVERGING_CMAP
    assert (scale.vmin, scale.vmax) == pytest.approx((-99.0, 99.0))


def test_the_percentile_scale_of_a_positive_field_is_the_pooled_percentiles() -> None:
    scale = scale_for(False, [RAMP[:50], RAMP[50:]], percentile=True)

    assert scale.cmap == SEQUENTIAL_CMAP
    assert (scale.vmin, scale.vmax) == pytest.approx((1.0, 99.0))


def test_the_two_default_maps_differ() -> None:
    assert DIVERGING_CMAP != SEQUENTIAL_CMAP


def test_fixed_limits_are_kept_as_given() -> None:
    scale = fixed(-1.0, 1.0, cmap="m")

    assert (scale.cmap, scale.vmin, scale.vmax) == ("m", -1.0, 1.0)


def test_fixed_limits_must_increase() -> None:
    with pytest.raises(ValueError, match="vmin < vmax"):
        fixed(1.0, 1.0, cmap="m")


def test_padded_limits_widen_the_data_range_by_5_percent_each_side() -> None:
    low, high = padded_limits([np.array([0.0, 10.0])], symmetric=False)

    assert (low, high) == pytest.approx((-0.5, 10.5))


def test_symmetric_padded_limits_are_centred_on_zero() -> None:
    low, high = padded_limits([np.array([-2.0, 10.0])], symmetric=True)

    assert (low, high) == pytest.approx((-11.0, 11.0))


def test_the_percentile_rule_of_the_figures_and_the_videos_is_one_to_ninety_nine() -> (
    None
):
    assert (LOW_PERCENTILE, HIGH_PERCENTILE) == (1.0, 99.0)


@pytest.mark.parametrize(
    ("low", "high", "symmetric", "expected"),
    [
        pytest.param(2.0, 5.0, False, (2.0, 5.0), id="spans-something"),
        pytest.param(3.0, 3.0, False, (3.0, 4.0), id="one-sided"),
        pytest.param(0.0, 0.0, True, (-1.0, 1.0), id="symmetric"),
    ],
)
def test_a_range_that_spans_nothing_is_widened_and_one_that_does_is_kept(
    low: float, high: float, symmetric: bool, expected: tuple[float, float]
) -> None:
    assert widen_empty_range(low, high, symmetric=symmetric) == expected


def test_symlog_is_the_transform_of_a_matplotlib_symlog_axis() -> None:
    values = np.array([-1e3, -2.0, -1e-3, 0.0, 1e-4, 1e-3, 0.5, 40.0, 1e6])
    fig, ax = plt.subplots()
    try:
        ax.set_yscale("symlog", linthresh=1e-3, linscale=SYMLOG_LINSCALE)
        on_axis = ax.yaxis.get_transform().transform(values)
    finally:
        plt.close(fig)

    np.testing.assert_allclose(symlog(values, 1e-3), on_axis, rtol=1e-12)


@pytest.mark.property
@settings(max_examples=40)
@given(values=st_k.signed_tensor((16,), bound=1e6))
def test_symlog_is_inverted_by_its_inverse(values: object) -> None:
    array = np.asarray(values)

    np.testing.assert_allclose(
        symlog_inverse(symlog(array, 0.01), 0.01), array, rtol=1e-9, atol=1e-12
    )


def test_the_symlog_threshold_follows_the_first_percentile_of_the_positive_values() -> (
    None
):
    values = np.concatenate([[-5.0, 0.0], np.logspace(-3, 3, 101)])

    assert symlog_threshold(values) == pytest.approx(
        np.quantile(values[values > 0], 0.01)
    )


def test_the_symlog_threshold_is_not_below_a_floor_set_by_the_largest_value() -> None:
    values = np.concatenate([np.full(200, 1e-30), [1e6]])

    assert symlog_threshold(values) == pytest.approx(1e6 * 1e-8)


def test_the_symlog_threshold_of_values_that_are_never_positive_is_one() -> None:
    assert symlog_threshold(np.array([-1.0, 0.0, np.nan])) == 1.0


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        pytest.param([1.0, 10.0], "linear", id="under-three-decades"),
        pytest.param([1e-6, 1.0], "symlog", id="six-decades"),
        pytest.param([1e-6, 1e30], "linear", id="beyond-twelve-decades"),
        pytest.param([-1.0, 1.0], "linear", id="not-positive"),
        pytest.param([1e-6, 1.0, np.nan, -3.0], "symlog", id="finite-positive-only"),
        pytest.param([np.nan], "linear", id="no-finite-value"),
    ],
)
def test_a_positive_range_over_three_to_twelve_decades_gets_a_symlog_axis(
    values: list[float], expected: str
) -> None:
    assert auto_y_scale(np.array(values)) == expected


def test_the_limits_of_a_log_axis_are_padded_in_decades() -> None:
    low, high = padded_limits([np.array([1e-2, 1e2])], symmetric=False, y_scale="log")

    np.testing.assert_allclose(np.log10([low, high]), [-2.2, 2.2])


def test_the_limits_of_a_log_axis_need_positive_values() -> None:
    with pytest.raises(ValueError, match="positive"):
        padded_limits([np.array([0.0, 1.0])], symmetric=False, y_scale="log")


def test_the_limits_of_a_symlog_axis_are_padded_along_the_axis_and_hold_the_data() -> (
    None
):
    data = np.array([-1.0, 0.0, 1e-3, 5.0])

    low, high = padded_limits([data], symmetric=False, y_scale="symlog", linthresh=1e-2)

    on_axis = symlog(np.array([low, high]), 1e-2)
    span = symlog(np.array([5.0]), 1e-2) - symlog(np.array([-1.0]), 1e-2)
    np.testing.assert_allclose(
        on_axis,
        [
            symlog(np.array([-1.0]), 1e-2)[0] - 0.05 * span[0],
            symlog(np.array([5.0]), 1e-2)[0] + 0.05 * span[0],
        ],
        rtol=1e-9,
    )
    assert low < data.min() and data.max() < high


def test_the_limits_of_a_line_panel_are_the_padded_range_of_its_data() -> None:
    low, high = line_limits([np.array([1.0, 3.0]), np.array([2.0, np.nan])])

    assert (low, high) == padded_limits(
        [np.array([1.0, 3.0]), np.array([2.0])], symmetric=False
    )
    assert low < 1.0 and high > 3.0


@pytest.mark.parametrize(
    ("value", "limits"),
    [(4.0, (2.0, 6.0)), (-4.0, (-6.0, -2.0)), (0.0, (-1.0, 1.0))],
)
def test_a_constant_line_is_centred_with_room_in_proportion_to_its_size(
    value: float, limits: tuple[float, float]
) -> None:
    assert line_limits([np.full(5, value)]) == limits


def test_a_constant_log_range_is_a_decade_wide() -> None:
    low, high = padded_limits([np.full(3, 7.0)], symmetric=False, y_scale="log")

    assert high / low == pytest.approx(10.0**1.1)
