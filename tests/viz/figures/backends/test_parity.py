# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The cross-backend contract: one spec shows the same data the same way on every backend.

Each case is one figure spec (built from data by a builder, or written out by hand to
reach a spec element no builder uses yet). It is rendered by matplotlib and by Plotly,
and `tests.support.figures.panel_contents` reads from each figure, for every panel, the
plotted array, the colour limits, the colormap, the captions, the overlay count, the
hatch of the overlays that have one and the lines; the two readings must be equal.
`render` never needs a browser. Known limits that the readings do not cover: fonts, and
where colourbars and the legend sit.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import torch
from neurde.config.components.plots import PlotRolloutStaticConfig
from neurde.io.rollout.geometry_metadata import BoundaryDisplayStyle, BoundaryOverlay
from neurde.solver.lbm.boundaries.walls.conditions.momentum import (
    StationaryNoSlip,
)
from neurde.viz.figures.backends.base import BackendName
from neurde.viz.figures.build.comparison import ComparisonOptions, comparison_figure
from neurde.viz.figures.build.correlation import (
    correlation_figure,
    spatial_correlation_matrix,
)
from neurde.viz.figures.build.heatmap import heatmap_figure
from neurde.viz.figures.build.periodic_flow import (
    STATISTICS_PANELS,
    PowerLawGuide,
    cascade_spectra_figure,
    correlations_figure,
    energy_spectra_figure,
    shell_spectra_figure,
    statistics_figure,
    structure_functions_figure,
)
from neurde.viz.figures.build.snapshot import (
    field_snapshot_figure,
    line_snapshot_figure,
)
from neurde.viz.figures.spec import (
    ColorScale,
    FigureSpec,
    HeatmapPanel,
    LegendEntry,
    LinePanel,
    Series,
)
from tests.support.figures import (
    HeatmapContents,
    Render,
    assert_same_panels,
    colorbar_labels,
    figure_title,
    legend_labels,
    panel_contents,
)

type Case = Callable[[], FigureSpec]

NY, NX = 3, 4


def fields(channels: int, *spatial: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((channels, *spatial)) for _ in range(2)]


def compared(*data: np.ndarray, **options: object) -> FigureSpec:
    return comparison_figure(
        list(data), "lb", ComparisonOptions.model_validate(options)
    )


def a_pair() -> FigureSpec:
    return compared(*fields(2, 5, 3))


def a_pair_with_selected_channels_and_a_symmetric_range() -> FigureSpec:
    return compared(*fields(3, 5, 3, seed=1), channel_indices=[2, 0], symmetric=True)


def a_pair_with_a_log_error() -> FigureSpec:
    return compared(*fields(2, 5, 3, seed=2), error_log_scale=True)


def a_lone_dataset() -> FigureSpec:
    return compared(fields(3, 5, 3, seed=3)[0])


def a_lone_symmetric_dataset() -> FigureSpec:
    return compared(fields(2, 5, 3, seed=4)[0], symmetric=True)


def a_lattice_tensor_pair() -> FigureSpec:
    return compared(*fields(2, 2, 6, 3, seed=5))


def lines() -> FigureSpec:
    return compared(*fields(2, 9, seed=6))


def a_lone_line() -> FigureSpec:
    return compared(fields(1, 9, seed=7)[0], symmetric=True)


def a_line_out_of_a_2d_pair() -> FigureSpec:
    return compared(*fields(2, 5, 7, seed=8), line_out=[1, 2])


def a_scalar_heatmap() -> FigureSpec:
    return heatmap_figure(
        np.arange(NY * NX, dtype=np.float64).reshape(NY, NX) ** 2, title="iters"
    )


def a_heatmap_with_surface_and_interior_overlays() -> FigureSpec:
    surface = BoundaryOverlay(
        mask=torch.tensor([[True] * NX, [False] * NX, [False] * NX]),
        style=StationaryNoSlip.DISPLAY,
        kind="surface",
    )
    interior = BoundaryOverlay(
        mask=torch.tensor(
            [[False] * NX, [False, True, True, False], [False, True, True, False]]
        ),
        style=BoundaryDisplayStyle(
            key="fixed_equilibrium",
            label="fixed eq. interior",
            color="#B279A2",
            hatch="..",
            fill_interior=True,
        ),
        kind="interior",
    )
    return heatmap_figure(
        np.random.default_rng(9).standard_normal((NY, NX)),
        title="with layers",
        overlays=[surface, interior],
    )


def a_2d_result() -> dict[str, torch.Tensor | float | str]:
    rng = np.random.default_rng(10)
    return {
        "x": torch.linspace(0.1, 0.9, NX, dtype=torch.float64),
        "y": torch.linspace(0.1, 0.5, NY, dtype=torch.float64),
        "t": 1.5,
        "group": "toy",
        "density": torch.tensor(rng.uniform(1.0, 2.0, (NY, NX))),
        "velocity": torch.tensor(rng.standard_normal((2, NY, NX))),
        "pressure": torch.tensor(rng.uniform(1.0, 2.0, (NY, NX))),
    }


def a_2d_snapshot() -> FigureSpec:
    return field_snapshot_figure(a_2d_result(), PlotRolloutStaticConfig())


def a_symmetric_2d_snapshot_with_a_view_and_equal_cells() -> FigureSpec:
    static = PlotRolloutStaticConfig(
        symmetric=True, aspect="equal", xlim=(0.2, 0.6), ylim=(0.1, 0.4)
    )
    return field_snapshot_figure(a_2d_result(), static, fields=["velocity", "density"])


def a_2d_snapshot_with_overlays() -> FigureSpec:
    mask = torch.zeros(NY, NX, dtype=torch.bool)
    mask[0] = True
    wall = BoundaryOverlay(mask=mask, style=StationaryNoSlip.DISPLAY, kind="surface")
    return field_snapshot_figure(
        a_2d_result(), PlotRolloutStaticConfig(), overlays=[wall]
    )


def a_1d_result(n: int = 12) -> dict[str, torch.Tensor | float | str | int]:
    x = torch.linspace(0.0, 1.0, n, dtype=torch.float64)
    return {
        "x": x,
        "t": 0.25,
        "group": "sod",
        "nx": n,
        "density": 1.0 - 0.8 * x,
        "velocity": x * (1.0 - x),
        "pressure": 10.0 ** (-6.0 * x),
        "temperature": 1.0 - 0.5 * x,
    }


def a_1d_snapshot_with_a_reference(layout: str) -> FigureSpec:
    result = a_1d_result()
    reference = {
        key: 1.05 * value
        for key, value in result.items()
        if key in ("density", "velocity", "pressure", "temperature")
        and isinstance(value, torch.Tensor)
    }
    static = PlotRolloutStaticConfig.model_validate({"layout": layout})
    return line_snapshot_figure(result, static, reference=reference)


def a_1d_snapshot_with_panels_and_a_reference() -> FigureSpec:
    return a_1d_snapshot_with_a_reference("panels")


def a_1d_snapshot_as_a_row_with_a_reference() -> FigureSpec:
    return a_1d_snapshot_with_a_reference("row")


def a_1d_snapshot_with_log_and_symlog_axes() -> FigureSpec:
    static = PlotRolloutStaticConfig(
        y_scales={"pressure": "log", "temperature": "symlog", "density": "symlog"}
    )
    return line_snapshot_figure(a_1d_result(), static)


def a_1d_snapshot_of_a_few_fields() -> FigureSpec:
    result = {k: v for k, v in a_1d_result().items() if k != "temperature"}
    return line_snapshot_figure(result, PlotRolloutStaticConfig(layout="panels"))


def a_correlation_matrix() -> FigureSpec:
    channels = np.random.default_rng(11).standard_normal((3, NY, NX))
    return correlation_figure(
        spatial_correlation_matrix(channels, method="spearman"),
        channel_labels=["q0", "q1", "q2"],
        title="Geq",
        method="spearman",
    )


def a_hand_written_mixed_grid() -> FigureSpec:
    """Every element the builders do not yet reach: a gap, a log axis, a labelled
    heatmap with a colourbar label, a figure title and a patch legend entry."""
    x = np.arange(1.0, 8.0)
    heat = HeatmapPanel(
        title="h",
        values=np.linspace(-1.0, 3.0, 6).reshape(2, 3),
        x_edges=np.array([0.0, 1.0, 2.0, 3.0]),
        y_edges=np.array([10.0, 11.0, 12.0]),
        scale=ColorScale("magma", -1.0, 3.0),
        colorbar_label="K",
        xlabel="x",
        ylabel="y",
    )
    line = LinePanel(
        title="l",
        x=x,
        series=(Series("a", x**2, "red", 0.7), Series("b", 3.0 * x, "green")),
        y_lim=(0.5, 80.0),
        y_scale="log",
    )
    return FigureSpec(
        grid=((heat, line), (line, None)),
        size=(8.0, 6.0),
        title="mixed",
        legend=(
            LegendEntry("a", "red", "line", 0.7),
            LegendEntry("wall", "#7F7F7F", "patch", hatch="//"),
        ),
    )


K = np.arange(0.0, 17.0)
R = np.arange(0.0, 9.0)


def periodic_spectra(**fields: np.ndarray) -> dict[int, dict[str, np.ndarray]]:
    return {
        step: {"wavenumber": K, **{n: v / (1 + step) for n, v in fields.items()}}
        for step in (0, 10)
    }


def a_periodic_statistics_figure() -> FigureSpec:
    series = {"step": np.arange(4)} | {
        key: np.array([4.0, 3.0, 2.0, 1.0]) * (i + 1)
        for i, (key, _, _) in enumerate(STATISTICS_PANELS)
    }
    return statistics_figure(series)


def a_periodic_shell_spectrum() -> FigureSpec:
    with np.errstate(divide="ignore"):
        energy = K**-2.0
    return shell_spectra_figure({0: (K, energy), 10: (K, energy / 3.0)})


def periodic_structure_functions() -> FigureSpec:
    stats = {
        "separation": R,
        "S2": R**0.7 + 1e-3,
        "S4": R**1.3 + 1e-3,
        "xi2": np.linspace(1.5, 0.1, R.size),
        "ess_xi4_over_xi2": np.full_like(R, 1.8),
    }
    return structure_functions_figure({1: stats, 2: stats})


def periodic_correlations() -> FigureSpec:
    stats = {
        "separation": R,
        "two_point_correlation": np.cos(R),
        "normalized_two_point_correlation": np.cos(R),
    }
    return correlations_figure({1: stats})


def periodic_cascade_with_guides() -> FigureSpec:
    fields = periodic_spectra(
        energy_spectrum=K**1.0 + 1.0,
        enstrophy_spectrum=K**2.0 + 1.0,
        inverse_energy_cascade_compensated=K + 2.0,
        direct_enstrophy_cascade_compensated=K + 3.0,
    )
    return cascade_spectra_figure(
        fields,
        energy_guide=PowerLawGuide(-5 / 3, "$k^{-5/3}$", vertical_offset=0.5),
        enstrophy_guide=PowerLawGuide(-3.0, "$k^{-3}$", k_range=(3.0, 9.0)),
    )


def periodic_mhd_energy_with_a_split() -> FigureSpec:
    fields = periodic_spectra(
        energy_spectrum=K + 2.0,
        kinetic_energy_spectrum=K + 1.0,
        magnetic_energy_spectrum=K + 1.0,
        kolmogorov_compensated_energy_spectrum=K + 4.0,
    )
    return energy_spectra_figure(
        fields,
        spectrum_family="mhd_energy",
        energy_guide=PowerLawGuide(-5 / 3, "$k^{-5/3}$"),
    )


CASES = [
    pytest.param(a_pair, id="comparison-pair"),
    pytest.param(
        a_pair_with_selected_channels_and_a_symmetric_range,
        id="comparison-pair-selected-symmetric",
    ),
    pytest.param(a_pair_with_a_log_error, id="comparison-pair-log-error"),
    pytest.param(a_lone_dataset, id="comparison-lone"),
    pytest.param(a_lone_symmetric_dataset, id="comparison-lone-symmetric"),
    pytest.param(a_lattice_tensor_pair, id="comparison-lattice-tensor"),
    pytest.param(lines, id="comparison-lines"),
    pytest.param(a_lone_line, id="comparison-lone-line"),
    pytest.param(a_line_out_of_a_2d_pair, id="comparison-line-out"),
    pytest.param(a_scalar_heatmap, id="heatmap"),
    pytest.param(a_heatmap_with_surface_and_interior_overlays, id="heatmap-overlays"),
    pytest.param(a_2d_snapshot, id="snapshot-2d"),
    pytest.param(
        a_symmetric_2d_snapshot_with_a_view_and_equal_cells,
        id="snapshot-2d-symmetric-view",
    ),
    pytest.param(a_2d_snapshot_with_overlays, id="snapshot-2d-overlays"),
    pytest.param(
        a_1d_snapshot_with_panels_and_a_reference, id="snapshot-1d-panels-reference"
    ),
    pytest.param(
        a_1d_snapshot_as_a_row_with_a_reference, id="snapshot-1d-row-reference"
    ),
    pytest.param(a_1d_snapshot_with_log_and_symlog_axes, id="snapshot-1d-log-symlog"),
    pytest.param(a_1d_snapshot_of_a_few_fields, id="snapshot-1d-few-fields"),
    pytest.param(a_correlation_matrix, id="correlation-matrix"),
    pytest.param(a_hand_written_mixed_grid, id="hand-written-mixed-grid"),
    pytest.param(a_periodic_statistics_figure, id="periodic-statistics"),
    pytest.param(a_periodic_shell_spectrum, id="periodic-shell-spectrum"),
    pytest.param(periodic_structure_functions, id="periodic-structure-functions"),
    pytest.param(periodic_correlations, id="periodic-correlations"),
    pytest.param(periodic_cascade_with_guides, id="periodic-cascade-guides"),
    pytest.param(periodic_mhd_energy_with_a_split, id="periodic-mhd-split"),
]


@pytest.mark.parametrize("case", CASES)
def test_both_backends_draw_the_same_panels(case: Case, render: Render) -> None:
    spec = case()

    on_matplotlib = panel_contents(render("matplotlib", spec))
    on_plotly = panel_contents(render("plotly", spec))

    drawn = [p for row in spec.grid for p in row if p is not None]
    assert len(on_matplotlib) == len(drawn)
    assert_same_panels(on_matplotlib, on_plotly)


@pytest.mark.parametrize("case", CASES)
def test_both_backends_draw_the_same_legend_and_title(
    case: Case, render: Render
) -> None:
    spec = case()

    matplotlib_figure, plotly_figure = (
        render("matplotlib", spec),
        render("plotly", spec),
    )

    assert legend_labels(matplotlib_figure) == [e.label for e in spec.legend]
    assert legend_labels(plotly_figure) == [e.label for e in spec.legend]
    title = "\n".join(t for t in (spec.title, spec.subtitle) if t)
    assert figure_title(matplotlib_figure) == figure_title(plotly_figure) == title


@pytest.mark.parametrize("case", CASES)
def test_the_panels_drawn_are_the_values_and_limits_of_the_spec(
    case: Case, render: Render
) -> None:
    spec = case()
    heatmaps = [p for row in spec.grid for p in row if isinstance(p, HeatmapPanel)]

    for name in ("matplotlib", "plotly"):
        drawn = [
            c
            for c in panel_contents(render(name, spec))
            if isinstance(c, HeatmapContents)
        ]
        assert len(drawn) == len(heatmaps)
        for contents, panel in zip(drawn, heatmaps, strict=True):
            np.testing.assert_array_equal(contents.array, panel.values)
            assert (contents.vmin, contents.vmax) == (
                panel.scale.vmin,
                panel.scale.vmax,
            )
            assert contents.cmap == panel.scale.cmap
            assert contents.overlays == len(panel.overlays)


@pytest.mark.parametrize("case", CASES)
def test_both_backends_hatch_the_overlays_that_ask_for_it(
    case: Case, render: Render
) -> None:
    spec = case()
    asked = [
        tuple(o.hatch for o in p.overlays if o.hatch)
        for row in spec.grid
        for p in row
        if isinstance(p, HeatmapPanel)
    ]

    for name in ("matplotlib", "plotly"):
        drawn = [
            c.hatches
            for c in panel_contents(render(name, spec))
            if isinstance(c, HeatmapContents)
        ]
        assert drawn == asked


def test_the_overlay_case_has_a_hatched_and_a_plain_layer() -> None:
    (panel,) = a_heatmap_with_surface_and_interior_overlays().grid[0]

    assert isinstance(panel, HeatmapPanel)
    assert [o.hatch for o in panel.overlays] == [None, ".."]


@pytest.mark.parametrize("case", CASES)
def test_both_backends_draw_the_colourbars_of_the_spec(
    case: Case, render: Render
) -> None:
    spec = case()
    if spec.colorbar_label is not None:
        expected = [spec.colorbar_label]
    else:
        expected = [
            p.colorbar_label
            for row in spec.grid
            for p in row
            if isinstance(p, HeatmapPanel) and p.colorbar
        ]

    assert colorbar_labels(render("matplotlib", spec)) == expected
    assert colorbar_labels(render("plotly", spec)) == expected


# --- colour by meaning ------------------------------------------------------------------

DIVERGING, SEQUENTIAL = ("RdBu_r", True), ("viridis", False)


def a_signed_pair() -> FigureSpec:
    return compared(*fields(1, 5, 3, seed=12), symmetric=True)


def a_positive_pair() -> FigureSpec:
    pred, target = fields(1, 5, 3, seed=13)
    return compared(np.abs(pred) + 1.0, np.abs(target) + 1.0, symmetric=False)


def a_positive_pair_of_unknown_meaning() -> FigureSpec:
    pred, target = fields(1, 5, 3, seed=14)
    return compared(np.abs(pred) + 1.0, np.abs(target) + 1.0)


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        pytest.param(a_signed_pair, [DIVERGING] * 3, id="signed-pair"),
        pytest.param(
            a_positive_pair, [SEQUENTIAL, SEQUENTIAL, DIVERGING], id="positive-pair"
        ),
        pytest.param(
            a_positive_pair_of_unknown_meaning,
            [SEQUENTIAL, SEQUENTIAL, DIVERGING],
            id="unknown-positive-pair",
        ),
        pytest.param(a_pair, [DIVERGING] * 6, id="unknown-pair-straddling-zero"),
        pytest.param(
            a_2d_snapshot,
            [SEQUENTIAL, DIVERGING, DIVERGING, SEQUENTIAL],
            id="snapshot-by-field",
        ),
        pytest.param(a_scalar_heatmap, [SEQUENTIAL], id="heatmap"),
        pytest.param(a_correlation_matrix, [DIVERGING] * 3, id="correlation"),
    ],
)
@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_both_backends_colour_a_panel_by_what_it_shows(
    case: Case,
    expected: list[tuple[str, bool]],
    backend: BackendName,
    render: Render,
) -> None:
    drawn = [
        c
        for c in panel_contents(render(backend, case()))
        if isinstance(c, HeatmapContents)
    ]

    assert [(c.cmap, c.vmin == -c.vmax) for c in drawn] == expected
