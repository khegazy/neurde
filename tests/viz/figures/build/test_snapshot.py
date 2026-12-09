# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What the observable snapshot spec holds: `neurde/viz/figures/build/snapshot.py`.

The builders take the snapshot dict in display order (``(ny, nx)``, first axis up, as the
rollout reader hands it) and return a `FigureSpec`; both backends draw that spec the same
(`tests/viz/figures/backends/test_parity.py`). Where the pixels land is in
`tests/viz/figures/test_pixels.py`.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
import torch
from neurde.config.components.plots import PlotRolloutStaticConfig, YScale
from neurde.io.rollout.geometry_metadata import BoundaryDisplayStyle, BoundaryOverlay
from neurde.viz.figures.build.snapshot import (
    field_snapshot_figure,
    line_snapshot_figure,
)
from neurde.viz.figures.spec import HeatmapPanel, LinePanel
from neurde.viz.rollout.fields import TIME_CONVECTION_LABEL, gradient_magnitude

NX, NY = 5, 3
F64 = torch.float64
STATIC = PlotRolloutStaticConfig()

type Result = dict[str, Any]


def a_2d_result() -> Result:
    rng = np.random.default_rng(0)
    return {
        "x": torch.linspace(0.1, 0.9, NX, dtype=F64),
        "y": torch.linspace(0.1, 0.5, NY, dtype=F64),
        "t": 1.5,
        "group": "toy",
        "density": torch.tensor(rng.uniform(1.0, 2.0, (NY, NX))),
        "velocity": torch.tensor(rng.standard_normal((2, NY, NX))),
        "pressure": torch.tensor(rng.uniform(1.0, 2.0, (NY, NX))),
    }


def heatmaps(spec_grid: tuple[tuple[object, ...], ...]) -> list[HeatmapPanel]:
    return [p for row in spec_grid for p in row if isinstance(p, HeatmapPanel)]


def line_panels(spec_grid: tuple[tuple[object, ...], ...]) -> list[LinePanel]:
    return [p for row in spec_grid for p in row if isinstance(p, LinePanel)]


def a_wall_overlay() -> BoundaryOverlay:
    mask = torch.zeros(NY, NX, dtype=torch.bool)
    mask[0] = True
    return BoundaryOverlay(
        mask=mask,
        style=BoundaryDisplayStyle(key="wall", label="wall", color="#4C78A8"),
        kind="surface",
    )


# --- 2-D field grid ------------------------------------------------------------------


def test_a_2d_snapshot_has_a_titled_panel_and_a_colorbar_per_field_component() -> None:
    spec = field_snapshot_figure(a_2d_result(), STATIC)

    panels = heatmaps(spec.grid)
    assert [p.title for p in panels] == ["Density", "$u_x$", "$u_y$", "Pressure"]
    assert [p.colorbar_label for p in panels] == [p.title for p in panels]
    assert all(p.colorbar for p in panels)
    assert {(p.xlabel, p.ylabel) for p in panels} == {("x", "y")}
    assert spec.title == f"toy  {TIME_CONVECTION_LABEL} = 1.5000"


def test_a_2d_snapshot_shows_each_slab_as_given_between_the_cell_edges() -> None:
    result = a_2d_result()

    density, ux, uy, pressure = heatmaps(field_snapshot_figure(result, STATIC).grid)

    np.testing.assert_array_equal(density.values, result["density"].numpy())
    np.testing.assert_array_equal(ux.values, result["velocity"][0].numpy())
    np.testing.assert_array_equal(uy.values, result["velocity"][1].numpy())
    np.testing.assert_array_equal(pressure.values, result["pressure"].numpy())
    for panel in (density, ux, uy, pressure):
        np.testing.assert_allclose(panel.x_range, (0.0, 1.0), atol=1e-12)
        np.testing.assert_allclose(panel.y_range, (0.0, 0.6), atol=1e-12)


def test_a_signed_field_is_diverging_and_the_others_sequential() -> None:
    panels = heatmaps(field_snapshot_figure(a_2d_result(), STATIC).grid)

    assert [p.scale.cmap for p in panels] == ["viridis", "RdBu_r", "RdBu_r", "viridis"]


def test_a_positive_panel_spans_its_raw_minimum_and_maximum() -> None:
    result = a_2d_result()

    density, _, _, pressure = heatmaps(field_snapshot_figure(result, STATIC).grid)

    for panel, name in ((density, "density"), (pressure, "pressure")):
        values = result[name].numpy()
        assert (panel.scale.vmin, panel.scale.vmax) == (values.min(), values.max())


def test_a_signed_panel_is_centred_on_zero_without_asking() -> None:
    result = a_2d_result()
    result["velocity"] = result["velocity"] + 3.0

    _, ux, uy, _ = heatmaps(field_snapshot_figure(result, STATIC).grid)

    for panel, component in zip((ux, uy), result["velocity"].numpy(), strict=True):
        bound = np.abs(component).max()
        assert (panel.scale.vmin, panel.scale.vmax) == (-bound, bound)


def test_a_symmetric_2d_snapshot_makes_every_panel_signed() -> None:
    result = a_2d_result()
    static = PlotRolloutStaticConfig(symmetric=True)

    density, *_ = heatmaps(field_snapshot_figure(result, static).grid)

    bound = np.abs(result["density"].numpy()).max()
    assert density.scale.cmap == "RdBu_r"
    assert (density.scale.vmin, density.scale.vmax) == (-bound, bound)


@pytest.mark.parametrize(
    ("values", "cmap"),
    [
        pytest.param(np.linspace(-1.0, 2.0, NY * NX), "RdBu_r", id="straddles-zero"),
        pytest.param(np.linspace(1.0, 2.0, NY * NX), "viridis", id="one-sided"),
        pytest.param(np.linspace(-0.01, 2.0, NY * NX), "viridis", id="undershoot"),
    ],
)
def test_a_field_without_a_known_meaning_is_signed_when_its_values_straddle_zero(
    values: np.ndarray, cmap: str
) -> None:
    result = a_2d_result() | {
        "a_field_nobody_named": torch.tensor(values.reshape(NY, NX))
    }

    (panel,) = heatmaps(
        field_snapshot_figure(result, STATIC, fields=["a_field_nobody_named"]).grid
    )

    assert panel.scale.cmap == cmap


def test_three_panels_fill_two_columns_and_the_spare_cell_stays_empty() -> None:
    result = a_2d_result() | {"temperature": torch.ones(NY, NX, dtype=F64)}

    spec = field_snapshot_figure(
        result, STATIC, fields=["density", "pressure", "temperature"]
    )

    assert [[p is None for p in row] for row in spec.grid] == [
        [False, False],
        [False, True],
    ]
    assert len(heatmaps(spec.grid)) == 3


def test_a_single_panel_is_a_single_cell() -> None:
    spec = field_snapshot_figure(a_2d_result(), STATIC, fields=["density"])

    assert [len(row) for row in spec.grid] == [1]


def test_the_chosen_limits_and_aspect_reach_every_panel() -> None:
    static = PlotRolloutStaticConfig(aspect="equal", xlim=(0.2, 0.6), ylim=(0.1, 0.3))

    for panel in heatmaps(field_snapshot_figure(a_2d_result(), static).grid):
        assert panel.x_range == (0.2, 0.6)
        assert panel.y_range == (0.1, 0.3)
        assert panel.aspect == "equal"


def test_without_limits_every_panel_shows_all_its_cells() -> None:
    for panel in heatmaps(field_snapshot_figure(a_2d_result(), STATIC).grid):
        assert panel.x_lim is None
        assert panel.y_lim is None
        assert panel.aspect == "auto"


def test_2d_overlays_are_on_every_panel_and_listed_once_in_the_figure_legend() -> None:
    spec = field_snapshot_figure(a_2d_result(), STATIC, overlays=[a_wall_overlay()])

    assert [len(p.overlays) for p in heatmaps(spec.grid)] == [1, 1, 1, 1]
    assert [e.label for e in spec.legend] == ["wall"]


def test_a_2d_snapshot_without_overlays_has_no_legend() -> None:
    assert field_snapshot_figure(a_2d_result(), STATIC).legend == ()


def test_an_overlay_that_does_not_fit_the_grid_is_refused() -> None:
    mask = torch.ones(NY + 1, NX, dtype=torch.bool)
    overlay = BoundaryOverlay(
        mask=mask,
        style=BoundaryDisplayStyle(key="wall", label="wall", color="#4C78A8"),
        kind="surface",
    )

    with pytest.raises(ValueError, match="does not match"):
        field_snapshot_figure(a_2d_result(), STATIC, overlays=[overlay])


def test_the_gradient_panel_is_the_gradient_magnitude_of_the_density() -> None:
    result = a_2d_result()

    (panel,) = heatmaps(
        field_snapshot_figure(result, STATIC, fields=["grad:density"]).grid
    )

    expected = gradient_magnitude(
        result["density"].numpy(), (result["y"].numpy(), result["x"].numpy())
    )
    np.testing.assert_array_equal(panel.values, expected)
    assert panel.title == r"$|\nabla \rho|$"
    assert panel.colorbar_label == panel.title


def test_a_gradient_panel_is_positive_whatever_its_field_means() -> None:
    """Vorticity is signed and drawn on the diverging map; its gradient magnitude is on
    the sequential one, between its own extremes."""
    result = a_2d_result()
    result["vorticity"] = result["density"] - 1.5

    signed, derived = heatmaps(
        field_snapshot_figure(
            result, STATIC, fields=["vorticity", "grad:vorticity"]
        ).grid
    )

    assert signed.scale.cmap == "RdBu_r"
    assert derived.scale.cmap == "viridis"
    assert (derived.scale.vmin, derived.scale.vmax) == (
        derived.values.min(),
        derived.values.max(),
    )


def test_the_gradient_of_a_plane_in_a_snapshot_is_its_slope_in_every_cell() -> None:
    result = a_2d_result()
    result["density"] = 3.0 * result["x"][None, :] - 2.0 * result["y"][:, None]

    (panel,) = heatmaps(
        field_snapshot_figure(result, STATIC, fields=["grad:density"]).grid
    )

    np.testing.assert_allclose(panel.values, np.hypot(3.0, 2.0))


def test_a_height_snapshot_labels_its_gradient_with_the_height() -> None:
    result = a_2d_result()
    result["height"] = result.pop("density")

    (panel,) = heatmaps(
        field_snapshot_figure(result, STATIC, fields=["grad:height"]).grid
    )

    assert panel.title == r"$|\nabla h|$"


def test_gradient_panels_keep_their_place_among_the_plain_fields() -> None:
    spec = field_snapshot_figure(
        a_2d_result(), STATIC, fields=["velocity", "grad:density", "density"]
    )

    assert [p.title for p in heatmaps(spec.grid)] == [
        "$u_x$",
        "$u_y$",
        r"$|\nabla \rho|$",
        "Density",
    ]


def test_a_field_the_result_does_not_hold_is_refused_with_what_it_holds() -> None:
    with pytest.raises(KeyError, match="Unknown 2D field 'magnetic_field'"):
        field_snapshot_figure(a_2d_result(), STATIC, fields=["magnetic_field"])


def test_the_gradient_of_a_field_the_result_does_not_hold_is_refused() -> None:
    with pytest.raises(KeyError, match="Unknown 2D field 'height'"):
        field_snapshot_figure(a_2d_result(), STATIC, fields=["grad:height"])


def test_the_gradient_of_a_vector_field_is_refused() -> None:
    with pytest.raises(ValueError, match="'velocity' is a vector field"):
        field_snapshot_figure(a_2d_result(), STATIC, fields=["grad:velocity"])


def test_a_2d_snapshot_of_no_fields_is_refused() -> None:
    result = {k: a_2d_result()[k] for k in ("x", "y", "t")}

    with pytest.raises(ValueError, match="No fields"):
        field_snapshot_figure(result, STATIC)


# --- 1-D line panels -----------------------------------------------------------------

FIELDS_1D = ("density", "velocity", "pressure", "temperature")


def a_1d_result() -> Result:
    return {
        "x": torch.linspace(0.0, 1.0, 8, dtype=F64),
        "t": 0.25,
        "group": "sod",
        "nx": 8,
        "density": torch.linspace(1.0, 0.125, 8, dtype=F64),
        "velocity": torch.linspace(0.0, 1.0, 8, dtype=F64),
        "pressure": torch.linspace(1.0, 0.1, 8, dtype=F64),
        "temperature": torch.linspace(1.0, 0.8, 8, dtype=F64),
    }


def a_reference() -> dict[str, torch.Tensor]:
    result = a_1d_result()
    return {key: 1.1 * result[key] for key in FIELDS_1D}


@pytest.mark.parametrize(
    ("layout", "grid"),
    [
        pytest.param("panels", (2, 2), id="panels"),
        pytest.param("row", (1, 4), id="row"),
    ],
)
def test_a_1d_snapshot_is_one_panel_per_field_with_a_reference_and_a_solver_line(
    layout: str, grid: tuple[int, int]
) -> None:
    result, reference = a_1d_result(), a_reference()
    static = PlotRolloutStaticConfig(layout=cast("Any", layout))

    spec = line_snapshot_figure(result, static, reference=reference)

    assert (len(spec.grid), len(spec.grid[0])) == grid
    panels = line_panels(spec.grid)
    assert [p.title for p in panels] == [
        "Density",
        "$u_x$",
        "Pressure",
        "Temperature",
    ]
    assert [p.ylabel for p in panels] == ["$\\rho$", "$u$", "$p$", "$T$"]
    assert {p.xlabel for p in panels} == {"x"}
    for panel, key in zip(panels, FIELDS_1D, strict=True):
        ref_line, solver_line = panel.series
        assert (ref_line.label, solver_line.label) == ("Reference", "Solver")
        np.testing.assert_array_equal(panel.x, result["x"].numpy())
        np.testing.assert_array_equal(solver_line.values, result[key].numpy())
        np.testing.assert_array_equal(ref_line.values, reference[key].numpy())
    assert [e.label for e in spec.legend] == ["Reference", "Solver"]


def test_a_1d_snapshot_of_three_fields_is_a_row_whatever_the_layout() -> None:
    result = a_1d_result()
    del result["temperature"]

    spec = line_snapshot_figure(result, PlotRolloutStaticConfig(layout="panels"))

    assert (len(spec.grid), len(spec.grid[0])) == (1, 3)


def test_a_1d_snapshot_without_a_reference_draws_the_solver_line_alone() -> None:
    spec = line_snapshot_figure(a_1d_result(), STATIC)

    assert [len(p.series) for p in line_panels(spec.grid)] == [1, 1, 1, 1]
    assert [e.label for e in spec.legend] == ["Solver"]


def test_a_reference_that_lacks_a_field_leaves_that_panel_with_the_solver_alone() -> (
    None
):
    reference = a_reference()
    del reference["pressure"]

    spec = line_snapshot_figure(a_1d_result(), STATIC, reference=reference)

    assert [len(p.series) for p in line_panels(spec.grid)] == [2, 2, 1, 2]


def test_a_1d_snapshot_is_titled_with_the_case_and_carries_the_grid_and_time() -> None:
    spec = line_snapshot_figure(a_1d_result(), STATIC)

    assert spec.title == "sod  |  Solver"
    assert spec.subtitle == f"nx=8 | {TIME_CONVECTION_LABEL}=0.250000"


def test_every_1d_panel_keeps_its_own_ticks() -> None:
    assert line_snapshot_figure(a_1d_result(), STATIC).shared_axes is False


def test_a_1d_snapshot_has_a_y_range_that_holds_every_line() -> None:
    spec = line_snapshot_figure(a_1d_result(), STATIC, reference=a_reference())

    for panel in line_panels(spec.grid):
        low, high = panel.y_lim
        assert all(
            low < series.values.min() and series.values.max() < high
            for series in panel.series
        )


def test_a_1d_result_with_no_observable_field_is_refused() -> None:
    with pytest.raises(ValueError, match="No observables"):
        line_snapshot_figure({"x": torch.arange(4.0), "t": 0.0}, STATIC)


# --- y scales ------------------------------------------------------------------------


def y_scales_of(result: Result, **scales: YScale) -> dict[str, str]:
    static = PlotRolloutStaticConfig(y_scales=scales)
    spec = line_snapshot_figure(result, static)
    return {
        key: panel.y_scale
        for key, panel in zip(FIELDS_1D, line_panels(spec.grid), strict=True)
    }


def test_the_scales_of_the_config_are_the_scales_of_its_fields() -> None:
    assert y_scales_of(a_1d_result(), pressure="log", temperature="symlog") == {
        "density": "linear",
        "velocity": "linear",
        "pressure": "log",
        "temperature": "symlog",
    }


def test_a_log_axis_is_limited_to_positive_values_and_holds_every_value() -> None:
    result = a_1d_result()

    spec = line_snapshot_figure(
        result, PlotRolloutStaticConfig(y_scales={"pressure": "log"})
    )

    pressure = line_panels(spec.grid)[2]
    low, high = pressure.y_lim
    assert 0.0 < low < result["pressure"].min().item()
    assert result["pressure"].max().item() < high


def test_a_symlog_axis_has_a_linear_core_set_from_the_data() -> None:
    result = a_1d_result()
    result["density"] = torch.logspace(-8.0, 0.0, 8, dtype=F64)

    spec = line_snapshot_figure(
        result, PlotRolloutStaticConfig(y_scales={"density": "symlog"})
    )

    density = line_panels(spec.grid)[0]
    assert density.y_scale == "symlog"
    assert 1e-14 <= density.y_linthresh <= 1.0


def test_a_log_axis_asked_for_a_field_that_is_not_positive_becomes_symlog() -> None:
    result = a_1d_result()
    result["pressure"] = torch.linspace(-1.0, 1.0, 8, dtype=F64)

    assert y_scales_of(result, pressure="log")["pressure"] == "symlog"


def test_a_positive_field_over_many_decades_is_symlog_unless_the_config_says_otherwise() -> (
    None
):
    result = a_1d_result()
    result["pressure"] = torch.logspace(-6.0, 0.0, 8, dtype=F64)

    assert y_scales_of(result)["pressure"] == "symlog"
    assert y_scales_of(result, pressure="linear")["pressure"] == "linear"


def test_a_field_that_is_not_positive_by_nature_is_never_scaled_by_its_range() -> None:
    result = a_1d_result()
    result["velocity"] = torch.logspace(-6.0, 0.0, 8, dtype=F64)

    assert y_scales_of(result)["velocity"] == "linear"


def test_the_range_of_a_log_axis_is_padded_in_decades() -> None:
    result = a_1d_result()
    result["pressure"] = torch.logspace(-2.0, 2.0, 8, dtype=F64)

    spec = line_snapshot_figure(
        result, PlotRolloutStaticConfig(y_scales={"pressure": "log"})
    )

    low, high = line_panels(spec.grid)[2].y_lim
    np.testing.assert_allclose(np.log10([low, high]), [-2.2, 2.2])


# --- the config of the scales --------------------------------------------------------


def test_a_scale_the_axes_do_not_know_is_refused() -> None:
    with pytest.raises(ValueError, match="y_scales"):
        PlotRolloutStaticConfig.model_validate({"y_scales": {"pressure": "sqrt"}})


def test_there_are_no_scales_unless_the_config_lists_them() -> None:
    assert PlotRolloutStaticConfig().y_scales == {}
