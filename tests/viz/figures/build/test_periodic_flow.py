# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The periodic-flow figures as specs: `neurde/viz/figures/build/periodic_flow.py`.

The spectra are analytic power laws, so what a panel must show (which lines, on which
axes, over which range) is known without running the analysis. Both backends draw every
figure the same (`tests/viz/figures/backends/test_parity.py`).
"""

from __future__ import annotations

import numpy as np
import pytest
from neurde.viz.figures.build.periodic_flow import (
    SPECTRUM_DECADES,
    STATISTICS_PANELS,
    PowerLawGuide,
    cascade_spectra_figure,
    correlations_figure,
    energy_spectra_figure,
    shell_spectra_figure,
    statistics_figure,
    structure_functions_figure,
)
from neurde.viz.figures.spec import FigureSpec, LinePanel

K = np.arange(0.0, 17.0)


def panels(spec: FigureSpec) -> list[LinePanel]:
    cells = [cell for row in spec.grid for cell in row if cell is not None]
    lines = [cell for cell in cells if isinstance(cell, LinePanel)]
    assert len(lines) == len(cells)
    return lines


def power_law(slope: float, scale: float = 1.0) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return scale * K**slope


def spectra(*steps: int, **fields: np.ndarray) -> dict[int, dict[str, np.ndarray]]:
    return {step: {"wavenumber": K, **fields} for step in steps}


def test_a_shell_spectrum_is_one_log_log_line_per_step_over_the_positive_shells() -> (
    None
):
    energy = {0: (K, power_law(-2.0)), 10: (K, power_law(-2.0, 0.5))}

    spec = shell_spectra_figure(energy)

    (panel,) = panels(spec)
    assert (panel.x_scale, panel.y_scale) == ("log", "log")
    np.testing.assert_array_equal(panel.x, K[1:])
    assert [s.label for s in panel.series] == [r"$t=0$", r"$t=10$"]
    np.testing.assert_allclose(panel.series[1].values, power_law(-2.0, 0.5)[1:])
    assert [e.label for e in spec.legend] == [r"$t=0$", r"$t=10$"]
    assert [s.color for s in panel.series] == [e.color for e in spec.legend]


def test_the_steps_of_a_figure_must_share_one_wavenumber_axis() -> None:
    skewed = {0: (K, power_law(-2.0)), 1: (K[:-1], power_law(-2.0)[:-1])}

    with pytest.raises(ValueError, match="share one x axis"):
        shell_spectra_figure(skewed)


def test_a_log_axis_leaves_a_gap_where_the_value_is_not_positive() -> None:
    energy = power_law(-2.0)
    energy[5] = 0.0
    energy[6] = -1.0
    energy[7] = np.nan

    (panel,) = panels(shell_spectra_figure({0: (K, energy)}))

    shown = panel.series[0].values
    assert np.isnan(shown[[4, 5, 6]]).all()
    assert np.isfinite(shown[[0, 1, 2, 3, 7]]).all()


def test_a_log_spectrum_spans_ten_decades_below_its_largest_value_at_most() -> None:
    steep = power_law(-12.0)

    (panel,) = panels(shell_spectra_figure({0: (K, steep)}))

    low, high = panel.y_lim
    assert high / low <= 10.0 ** (SPECTRUM_DECADES + 2.0)
    assert low > steep[-1]


def test_a_step_whose_spectrum_is_not_positive_anywhere_draws_nothing() -> None:
    dead = {0: (K, power_law(-2.0)), 1: (K, np.zeros_like(K))}

    spec = shell_spectra_figure(dead)

    assert [s.label for s in panels(spec)[0].series] == [r"$t=0$"]
    assert [e.label for e in spec.legend] == [r"$t=0$"]


def test_the_cascade_figure_has_two_spectra_and_two_compensated_when_there_are_any() -> (
    None
):
    plain = spectra(0, 4, energy_spectrum=power_law(-3.0), enstrophy_spectrum=K**1.0)
    compensated = {
        step: {
            **fields,
            "inverse_energy_cascade_compensated": power_law(0.0) + 1.0,
            "direct_enstrophy_cascade_compensated": power_law(0.0) + 2.0,
        }
        for step, fields in plain.items()
    }

    plain_panels = panels(cascade_spectra_figure(plain))
    compensated_panels = panels(cascade_spectra_figure(compensated))

    assert [p.title for p in plain_panels] == [
        "2D energy spectrum",
        "2D enstrophy spectrum",
    ]
    assert len(compensated_panels) == 4
    assert [p.y_scale for p in compensated_panels] == ["log", "log", "linear", "linear"]


def test_a_power_law_guide_follows_its_slope_through_the_spectrum_it_is_anchored_to() -> (
    None
):
    guide = PowerLawGuide(slope=-3.0, label=r"$k^{-3}$", vertical_offset=2.0)
    data = spectra(0, 4, energy_spectrum=power_law(-1.0, 5.0))

    spec = cascade_spectra_figure(data, energy_guide=guide)

    energy_panel = panels(spec)[0]
    line = energy_panel.series[-1]
    assert (line.label, line.dash) == (r"$k^{-3}$", "dash")
    ratio = line.values[1:] / line.values[:-1]
    np.testing.assert_allclose(ratio, (K[2:] / K[1:-1]) ** -3.0)
    middle = len(line.values) // 2
    assert line.values[middle] == pytest.approx(2.0 * 5.0 * K[1:][middle] ** -1.0)
    assert [e.dash for e in spec.legend if e.label == r"$k^{-3}$"] == ["dash"]


def test_a_guide_is_drawn_only_over_its_wavenumber_range() -> None:
    guide = PowerLawGuide(slope=-1.0, label="g", k_range=(4.0, 8.0))

    spec = energy_spectra_figure(
        spectra(0, energy_spectrum=power_law(-1.0)), energy_guide=guide
    )

    line = panels(spec)[0].series[-1]
    shown = K[1:][np.isfinite(line.values)]
    assert shown.min() == 4.0 and shown.max() == 8.0


def test_a_guide_without_the_spectrum_it_follows_is_not_drawn() -> None:
    guide = PowerLawGuide(slope=-1.0, label="g")

    spec = cascade_spectra_figure(
        spectra(0, enstrophy_spectrum=power_law(1.0)), energy_guide=guide
    )

    assert not [s for p in panels(spec) for s in p.series if s.label == "g"]


def test_an_mhd_flow_adds_the_split_of_the_last_step_in_three_line_styles() -> None:
    kinetic, magnetic = power_law(-2.0), power_law(-2.5, 0.5)
    data = {
        step: {
            "wavenumber": K,
            "energy_spectrum": kinetic + magnetic,
            "kinetic_energy_spectrum": kinetic,
            "magnetic_energy_spectrum": magnetic,
        }
        for step in (0, 30)
    }

    spec = energy_spectra_figure(data, spectrum_family="mhd_energy")

    total, split = panels(spec)
    assert total.title == "MHD total energy spectrum"
    assert split.title == r"MHD energy split, $t=30$"
    assert [(s.dash, s.color) for s in split.series] == [
        ("solid", "#262626"),
        ("dash", "#1f77b4"),
        ("dot", "#d62728"),
    ]
    assert {"dash", "dot"} <= {e.dash for e in spec.legend}


def test_a_hydrodynamic_flow_has_no_split_and_a_linear_compensated_panel() -> None:
    data = spectra(
        0, energy_spectrum=power_law(-5 / 3), kolmogorov_compensated_energy_spectrum=K
    )

    spectrum, compensated = panels(energy_spectra_figure(data))

    assert spectrum.title == "3D energy spectrum"
    assert (spectrum.y_scale, compensated.y_scale) == ("log", "linear")


def test_the_structure_functions_are_four_panels_and_the_ess_ratio_hides_domain_scale() -> (
    None
):
    r = np.arange(0.0, 9.0)
    xi2 = np.linspace(1.5, 0.1, r.size)
    stats = {
        "separation": r,
        "S2": r**0.7 + 1e-3,
        "S4": r**1.3 + 1e-3,
        "xi2": xi2,
        "ess_xi4_over_xi2": np.full_like(r, 1.8),
    }

    s2, s4, exponent, ess = panels(structure_functions_figure({1: stats}))

    assert [p.y_scale for p in (s2, s4, exponent, ess)] == [
        "log",
        "log",
        "linear",
        "linear",
    ]
    np.testing.assert_array_equal(s2.x, r[1:])
    assert ess.y_lim == (0.0, 3.2)
    ratio = ess.series[0].values
    assert np.isfinite(ratio[xi2[1:] > 0.25]).all()
    assert np.isnan(ratio[xi2[1:] <= 0.25]).all()


def test_the_correlations_are_two_linear_panels_over_the_separations() -> None:
    r = np.arange(0.0, 6.0)
    stats = {
        "separation": r,
        "two_point_correlation": np.cos(r),
        "normalized_two_point_correlation": np.cos(r) / np.cos(0.0),
    }

    left, right = panels(correlations_figure({0: stats}))

    assert (left.x_scale, left.y_scale) == ("linear", "linear")
    np.testing.assert_array_equal(left.x, r)
    np.testing.assert_allclose(right.series[0].values, np.cos(r))


def test_the_statistics_figure_is_one_panel_per_statistic_and_empty_where_there_is_none() -> (
    None
):
    step = np.arange(4)
    series = {"step": step, "kinetic_energy": np.array([4.0, 3.0, 2.0, 1.0])}

    spec = statistics_figure(series)

    drawn = panels(spec)
    assert [p.title for p in drawn] == [title for _, title, _ in STATISTICS_PANELS]
    assert all(len(row) == 3 for row in spec.grid)
    with_data = [p for p in drawn if p.series]
    assert [p.title for p in with_data] == ["Kinetic energy"]
    assert with_data[0].y_lim[0] < 1.0 and with_data[0].y_lim[1] > 4.0
    assert all(p.x_scale == "linear" for p in drawn)
