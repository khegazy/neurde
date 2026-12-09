# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/viz/rollout/snapshot.py`: one time index of a rollout file as a plottable dict,
and as a PNG drawn by the chosen backend.

Every file is what a real simulation of a small case writes (see
`tests/viz/conftest.py`). The figures are matplotlib; the figure a render saved is read
back with `tests.support.figures.panel_contents`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import h5py
import numpy as np
import pytest
import torch
from matplotlib.figure import Figure
from neurde.config.components.plots import PlotRolloutStaticConfig
from neurde.io.rollout.layout import time_disk_path
from neurde.io.rollout.read.grouped import GroupedRolloutReader
from neurde.viz.figures.backends.base import get_backend, save_figure
from neurde.viz.figures.build.snapshot import field_snapshot_figure
from neurde.viz.rollout.context import load_rollout_context
from neurde.viz.rollout.fields import (
    TIME_CONVECTION_LABEL,
    TIME_PHYSICAL_LABEL,
    gradient_magnitude,
)
from neurde.viz.rollout.snapshot import (
    build_snapshot_dict,
    field_comparison_snapshot_figure,
    load_analytic_field_reference,
    load_analytic_reference,
    render_snapshot,
    snapshot_output_path,
)
from tests.support.externals import saved_figures
from tests.support.figures import (
    HeatmapContents,
    LineContents,
    assert_same_panels,
    legend_labels,
    panel_contents,
)
from tests.support.rollout_files import rollout_copy, written_rollout


def test_a_one_dimensional_snapshot_holds_the_stored_pressure(sod_1d: Path) -> None:
    with GroupedRolloutReader.open(sod_1d) as reader:
        snap = build_snapshot_dict(reader, time_index=0)
        stored = reader.read_slab("pressure", 0)

    assert snap["density"].shape == (64,)
    np.testing.assert_array_equal(snap["pressure"].numpy(), stored)


def test_a_snapshot_is_drawn_against_convective_time_and_says_so(sod_1d: Path) -> None:
    with GroupedRolloutReader.open(sod_1d) as reader:
        snap = build_snapshot_dict(reader, time_index=1)
        convective = reader.read_time_values(channel="convection")[1]
        physical = reader.read_time_values(channel="physical")[1]

    assert snap["t"] == pytest.approx(convective)
    assert snap["t"] != pytest.approx(physical)
    assert snap["time_label"] == TIME_CONVECTION_LABEL


def test_a_snapshot_of_a_file_with_no_convective_time_is_labelled_physical(
    sod_1d: Path, tmp_path: Path
) -> None:
    path = rollout_copy(sod_1d, tmp_path / "physical_only.h5")
    with h5py.File(path, "a") as handle:
        del handle[time_disk_path("time_convection")]

    with GroupedRolloutReader.open(path) as reader:
        snap = build_snapshot_dict(reader, time_index=1)
        physical = reader.read_time_values(channel="physical")[1]

    assert snap["t"] == pytest.approx(physical)
    assert snap["time_label"] == TIME_PHYSICAL_LABEL


def test_the_analytic_reference_follows_physical_time_not_convective_time(
    sod_1d: Path, tmp_path: Path
) -> None:
    """
    The exact Riemann solution is self-similar in x / t: crossings are not its time.

    Doubling the recorded physical clock moves the reference; doubling the convective
    one leaves it where it was.
    """

    def reference(clock: str | None) -> np.ndarray:
        path = rollout_copy(sod_1d, tmp_path / f"{clock}.h5")
        if clock is not None:
            with h5py.File(path, "a") as handle:
                handle[time_disk_path(clock)][...] *= 2.0
        with GroupedRolloutReader.open(path) as reader:
            found = load_analytic_reference(
                reader, load_rollout_context(reader), time_index=1
            )
        assert found is not None
        return found["density"].numpy()

    unchanged = reference(None)

    assert not np.allclose(reference("time"), unchanged)
    np.testing.assert_array_equal(reference("time_convection"), unchanged)


def test_a_strip_snapshot_is_a_line_of_its_leading_axis(sod_strip: Path) -> None:
    with GroupedRolloutReader.open(sod_strip) as reader:
        snap = build_snapshot_dict(reader, time_index=0)

    assert snap["density"].shape == (32,)
    assert snap["velocity"].shape == (32,)


def test_a_two_dimensional_snapshot_transposes_disk_order_to_display(
    lbm_2d: Path,
) -> None:
    with GroupedRolloutReader.open(lbm_2d) as reader:
        raw = reader.read_slab("density", 0)
        snap = build_snapshot_dict(reader, time_index=0)

    assert raw.shape == (6, 4)
    np.testing.assert_array_equal(snap["density"].numpy(), raw.T)
    assert float(snap["x"][0]) < float(snap["x"][-1])
    assert float(snap["y"][0]) < float(snap["y"][-1])


def test_a_snapshot_does_not_invent_a_pressure_the_file_never_stored(
    mhd_2d: Path,
) -> None:
    with GroupedRolloutReader.open(mhd_2d) as reader:
        snap = build_snapshot_dict(reader, time_index=0)
        with pytest.raises(KeyError):
            reader.read_slab("pressure", 0)

    assert "pressure" not in snap


def test_a_shallow_water_snapshot_has_height_not_density(swe_2d: Path) -> None:
    with GroupedRolloutReader.open(swe_2d) as reader:
        snap = build_snapshot_dict(reader, time_index=0)

    assert "density" not in snap
    assert snap["height"].shape == (4, 6)
    assert snap["velocity"].shape == (2, 4, 6)


def test_an_mhd_snapshot_stacks_the_field_components_in_display_order(
    mhd_2d: Path,
) -> None:
    with GroupedRolloutReader.open(mhd_2d) as reader:
        snap = build_snapshot_dict(reader, time_index=0)
        components = [reader.read_slab("magnetic_field", 0, channel=c) for c in (0, 1)]

    assert snap["magnetic_field"].shape == (2, 4, 6)
    for channel, component in enumerate(components):
        np.testing.assert_array_equal(
            snap["magnetic_field"][channel].numpy(), component.T
        )


def test_the_analytic_reference_of_a_sod_rollout_is_sampled_on_its_grid(
    sod_1d: Path,
) -> None:
    with GroupedRolloutReader.open(sod_1d) as reader:
        reference = load_analytic_reference(
            reader, load_rollout_context(reader), time_index=1
        )

    assert reference is not None
    assert reference["density"].shape == (64,)
    assert reference["velocity"].shape == (64,)


def test_a_two_dimensional_rollout_has_no_analytic_reference(lbm_2d: Path) -> None:
    with GroupedRolloutReader.open(lbm_2d) as reader:
        assert load_analytic_reference(reader, load_rollout_context(reader)) is None
        with pytest.raises(ValueError, match="only for 1D"):
            load_analytic_reference(reader, load_rollout_context(reader), strict=True)


def test_the_reference_needs_the_recorded_pressure(
    sod_1d: Path, tmp_path: Path
) -> None:
    path = rollout_copy(sod_1d, tmp_path / "no_pressure.h5")
    with h5py.File(path, "a") as handle:
        del handle["observables/pressure"]

    with GroupedRolloutReader.open(path) as reader:
        assert (
            load_analytic_reference(reader, load_rollout_context(reader), time_index=1)
            is None
        )
        with pytest.raises(ValueError, match="observables/pressure"):
            load_analytic_reference(
                reader, load_rollout_context(reader), time_index=1, strict=True
            )


def test_a_file_with_the_old_case_attribute_has_no_analytic_overlay(
    sod_1d: Path, figures: list[Figure], tmp_path: Path
) -> None:
    """A file with ``case`` and no ``group`` has no overlay, as one with no reference
    attributes has, and it still renders."""
    path = rollout_copy(sod_1d, tmp_path / "old_case.h5")
    with h5py.File(path, "a") as handle:
        handle.attrs["case"] = handle.attrs["group"]
        del handle.attrs["group"]

    with GroupedRolloutReader.open(path) as reader:
        context = load_rollout_context(reader)
        assert load_analytic_reference(reader, context, time_index=1) is None
        with pytest.raises(ValueError, match="missing reference attr 'group'"):
            load_analytic_reference(reader, context, time_index=1, strict=True)
    render_snapshot(
        path, save_path=tmp_path / "snap.png", backend=MATPLOTLIB, show_reference=True
    )

    assert legend_labels(figures[-1]) == ["Solver"]


def test_the_reference_needs_the_recorded_gamma(sod_1d: Path, tmp_path: Path) -> None:
    path = rollout_copy(sod_1d, tmp_path / "no_gamma.h5")
    with h5py.File(path, "a") as handle:
        del handle.attrs["gamma"]

    with GroupedRolloutReader.open(path) as reader:
        assert (
            load_analytic_reference(reader, load_rollout_context(reader), time_index=1)
            is None
        )
        with pytest.raises(ValueError, match="gamma"):
            load_analytic_reference(
                reader, load_rollout_context(reader), time_index=1, strict=True
            )


def test_a_single_frame_is_written_where_asked(tmp_path: Path) -> None:
    base = tmp_path / "rmi.png"

    assert snapshot_output_path(base, time_index=7, n_outputs=1) == base


def test_several_frames_are_told_apart_by_their_time_index(tmp_path: Path) -> None:
    base = tmp_path / "rmi.png"

    out = snapshot_output_path(base, time_index=7000, n_outputs=3)

    assert out == tmp_path / "rmi_ti7000.png"


MATPLOTLIB = get_backend("matplotlib")


@pytest.fixture
def figures(monkeypatch: pytest.MonkeyPatch) -> list[Figure]:
    """The matplotlib figures saved so far, in order."""
    return saved_figures(monkeypatch)


@pytest.mark.parametrize("show_reference", [True, False], ids=["overlay", "bare"])
def test_a_one_dimensional_snapshot_is_written_with_or_without_the_reference(
    sod_1d: Path, tmp_path: Path, show_reference: bool
) -> None:
    out = tmp_path / "snap.png"

    render_snapshot(
        sod_1d, save_path=out, backend=MATPLOTLIB, show_reference=show_reference
    )

    assert out.stat().st_size > 0


def test_a_one_dimensional_snapshot_is_written_when_the_reference_cannot_be_drawn(
    sod_1d: Path, tmp_path: Path
) -> None:
    """Without ``gamma`` there is no overlay to sample, and the snapshot still
    writes."""
    path = rollout_copy(sod_1d, tmp_path / "no_gamma.h5")
    with h5py.File(path, "a") as handle:
        del handle.attrs["gamma"]
    out = tmp_path / "snap.png"

    render_snapshot(path, save_path=out, backend=MATPLOTLIB, show_reference=True)

    assert out.stat().st_size > 0


def test_a_rendered_1d_rollout_snapshot_overlays_the_analytic_reference(
    sod_1d: Path, figures: list[Figure], tmp_path: Path
) -> None:
    with GroupedRolloutReader.open(sod_1d) as reader:
        stored = reader.read_slab("density", 0)

    render_snapshot(
        sod_1d, save_path=tmp_path / "snap.png", backend=MATPLOTLIB, time_index=0
    )

    density = panel_contents(figures[-1])[0]
    assert isinstance(density, LineContents)
    reference_line, solver_line = density.lines
    assert (reference_line[0], solver_line[0]) == ("Reference", "Solver")
    np.testing.assert_array_equal(solver_line[4], stored)
    assert np.shape(reference_line[4]) == stored.shape
    assert legend_labels(figures[-1]) == ["Reference", "Solver"]


def test_a_rendered_1d_rollout_snapshot_without_the_reference_draws_the_solver_alone(
    sod_1d: Path, figures: list[Figure], tmp_path: Path
) -> None:
    render_snapshot(
        sod_1d,
        save_path=tmp_path / "snap.png",
        backend=MATPLOTLIB,
        show_reference=False,
    )

    panels = panel_contents(figures[-1])
    assert {len(p.lines) for p in panels if isinstance(p, LineContents)} == {1}


@pytest.mark.parametrize(
    ("layout", "grid"),
    [
        pytest.param("panels", (2, 2), id="panels"),
        pytest.param("row", (1, 4), id="row"),
    ],
)
def test_a_rendered_1d_rollout_snapshot_is_laid_out_as_asked(
    sod_1d: Path,
    figures: list[Figure],
    tmp_path: Path,
    layout: Literal["panels", "row"],
    grid: tuple[int, int],
) -> None:
    render_snapshot(
        sod_1d,
        save_path=tmp_path / "snap.png",
        backend=MATPLOTLIB,
        static=PlotRolloutStaticConfig(layout=layout),
    )

    spec = figures[-1].axes[0].get_gridspec()
    assert spec is not None
    assert (spec.nrows, spec.ncols) == grid


def test_the_y_scales_of_the_static_config_reach_the_rendered_1d_snapshot(
    sod_1d: Path, figures: list[Figure], tmp_path: Path
) -> None:
    render_snapshot(
        sod_1d,
        save_path=tmp_path / "snap.png",
        backend=MATPLOTLIB,
        static=PlotRolloutStaticConfig(
            y_scales={"pressure": "log", "temperature": "symlog"}
        ),
        show_reference=False,
    )

    scales = {
        p.title: p.y_scale
        for p in panel_contents(figures[-1])
        if isinstance(p, LineContents)
    }
    assert scales["Pressure"] == "log"
    assert scales["Temperature"] == "symlog"
    assert scales["Density"] == "linear"


@pytest.mark.parametrize("case", ["sedov", "leblanc"])
def test_the_case_of_a_rollout_does_not_choose_its_y_scales(
    sod_1d: Path, figures: list[Figure], tmp_path: Path, case: str
) -> None:
    """A scale is configured (``rollout_plots=sedov``), not guessed from the case id."""
    path = rollout_copy(sod_1d, tmp_path / f"{case}.h5")
    with h5py.File(path, "a") as handle:
        handle.attrs["group"] = case
        del handle["observables/temperature"]

    render_snapshot(
        path,
        save_path=tmp_path / "snap.png",
        backend=MATPLOTLIB,
        show_reference=False,
    )

    panels = panel_contents(figures[-1])
    assert len(panels) == 3
    assert {p.y_scale for p in panels if isinstance(p, LineContents)} == {"linear"}


def test_a_rendered_2d_rollout_snapshot_shows_the_stored_slab_transposed_to_ny_by_nx(
    lbm_2d: Path, figures: list[Figure], tmp_path: Path
) -> None:
    with GroupedRolloutReader.open(lbm_2d) as reader:
        stored = reader.read_slab("density", 0)

    render_snapshot(
        lbm_2d,
        save_path=tmp_path / "snap.png",
        backend=MATPLOTLIB,
        time_index=0,
        fields=["density"],
    )

    (density,) = panel_contents(figures[-1])
    assert isinstance(density, HeatmapContents)
    assert stored.shape == (6, 4)
    assert density.array.shape == (4, 6)
    np.testing.assert_array_equal(density.array, stored.T)
    assert density.title == "Density"


def test_a_two_dimensional_snapshot_draws_the_chosen_fields(
    lbm_2d: Path, tmp_path: Path
) -> None:
    out = tmp_path / "rmi.png"

    render_snapshot(
        lbm_2d,
        save_path=out,
        backend=MATPLOTLIB,
        fields=("grad:density", "velocity", "density"),
        static=PlotRolloutStaticConfig(aspect="equal", xlim=(0.0, 0.7), symmetric=True),
    )

    assert out.stat().st_size > 0


def centres(path: Path, axis: str) -> np.ndarray:
    """The physical cell centres of the ``axis`` of a rollout file."""
    with GroupedRolloutReader.open(path) as reader:
        grid = load_rollout_context(reader).grid
    return grid.cell_centers(
        "xyz".index(axis), device=torch.device("cpu"), dtype=torch.float64
    ).numpy()


def test_a_gradient_snapshot_of_a_ramp_is_the_slope_in_every_cell(
    lbm_2d_y_ramp: Path, figures: list[Figure], tmp_path: Path
) -> None:
    """``density = j`` rises by one per row, so its gradient is ``1 / dy`` everywhere,
    at the edge rows too."""
    dy = float(np.diff(centres(lbm_2d_y_ramp, "y")).mean())

    render_snapshot(
        lbm_2d_y_ramp,
        save_path=tmp_path / "snap.png",
        backend=MATPLOTLIB,
        time_index=0,
        fields=["grad:density"],
    )

    (gradient,) = panel_contents(figures[-1])
    assert isinstance(gradient, HeatmapContents)
    np.testing.assert_allclose(gradient.array, 1.0 / dy)
    assert gradient.title == r"$|\nabla \rho|$"
    assert gradient.cmap == "viridis"


def test_both_backends_draw_the_gradient_of_a_rollout_slab_as_a_positive_field(
    lbm_2d_y_parabola: Path,
) -> None:
    with GroupedRolloutReader.open(lbm_2d_y_parabola) as reader:
        snapshot = build_snapshot_dict(reader, time_index=0)
        stored = reader.read_slab("density", 0)
    spec = field_snapshot_figure(
        snapshot, PlotRolloutStaticConfig(), fields=["grad:density", "density"]
    )

    drawn = {}
    for name in ("matplotlib", "plotly"):
        backend = get_backend(name)
        figure = backend.render(spec)
        drawn[name] = panel_contents(figure)
        backend.close(figure)

    assert_same_panels(drawn["matplotlib"], drawn["plotly"])
    gradient, density = drawn["matplotlib"]
    assert isinstance(gradient, HeatmapContents)
    assert isinstance(density, HeatmapContents)
    expected = gradient_magnitude(
        stored.T, (centres(lbm_2d_y_parabola, "y"), centres(lbm_2d_y_parabola, "x"))
    )
    np.testing.assert_allclose(gradient.array, expected)
    assert (gradient.title, gradient.cmap) == (r"$|\nabla \rho|$", "viridis")
    assert (density.title, density.cmap) == ("Density", "viridis")
    assert (gradient.vmin, gradient.vmax) == (expected.min(), expected.max())


def test_fields_are_refused_for_a_one_dimensional_snapshot(
    sod_1d: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="only supported for 2D"):
        render_snapshot(
            sod_1d,
            save_path=tmp_path / "snap.png",
            backend=MATPLOTLIB,
            fields=["density"],
        )


@pytest.mark.slow
def test_a_plotly_snapshot_is_exported_through_kaleido(
    sod_1d: Path, tmp_path: Path
) -> None:
    out = tmp_path / "snap.png"

    render_snapshot(sod_1d, save_path=out, backend=get_backend("plotly"))

    assert out.read_bytes().startswith(b"\x89PNG")


@pytest.mark.slow
def test_the_2d_field_reference_is_sampled_on_the_rollouts_own_grid(
    acoustic_2d: Path,
) -> None:
    with GroupedRolloutReader.open(acoustic_2d) as reader:
        reference = load_analytic_field_reference(
            reader, load_rollout_context(reader), time_index=-1
        )

    assert reference is not None
    assert reference["density"].shape == (450, 450)
    assert torch.isfinite(reference["density"]).all()


def test_a_two_dimensional_rollout_with_no_field_reference_has_none(
    lbm_2d: Path,
) -> None:
    with GroupedRolloutReader.open(lbm_2d) as reader:
        assert (
            load_analytic_field_reference(reader, load_rollout_context(reader)) is None
        )


@pytest.mark.slow
def test_the_field_reference_follows_physical_time(
    acoustic_2d: Path, tmp_path: Path
) -> None:
    """Doubling the recorded physical clock moves the field reference."""
    path = rollout_copy(acoustic_2d, tmp_path / "doubled.h5")
    with h5py.File(path, "a") as handle:
        handle[time_disk_path("time")][...] *= 2.0

    with GroupedRolloutReader.open(acoustic_2d) as reader:
        unchanged = load_analytic_field_reference(
            reader, load_rollout_context(reader), time_index=-1
        )
    with GroupedRolloutReader.open(path) as reader:
        doubled = load_analytic_field_reference(
            reader, load_rollout_context(reader), time_index=-1
        )

    assert unchanged is not None and doubled is not None
    assert not torch.equal(unchanged["density"], doubled["density"])


def test_the_comparison_figure_is_none_when_nothing_overlaps(lbm_2d: Path) -> None:
    with GroupedRolloutReader.open(lbm_2d) as reader:
        ctx = load_rollout_context(reader)
        spec = field_comparison_snapshot_figure(
            reader, ctx, {"not_a_real_field": torch.zeros(6, 4)}
        )

    assert spec is None


def test_the_comparison_figure_is_the_prediction_target_and_difference_of_a_shared_field(
    lbm_2d: Path, figures: list[Figure], tmp_path: Path
) -> None:
    """Any 2-D rollout with a field the reference also names is drawn as the triptych;
    the reference here is the stored slab scaled, so the difference is known."""
    with GroupedRolloutReader.open(lbm_2d) as reader:
        ctx = load_rollout_context(reader)
        stored = reader.read_slab("density", 0)
        spec = field_comparison_snapshot_figure(
            reader, ctx, {"density": torch.tensor(1.01 * stored)}, time_index=0
        )
    assert spec is not None

    save_figure(MATPLOTLIB, spec, tmp_path / "snap.png")

    prediction, target, difference = panel_contents(figures[-1])
    assert isinstance(prediction, HeatmapContents)
    assert isinstance(target, HeatmapContents)
    assert isinstance(difference, HeatmapContents)
    assert [p.ylabel for p in (prediction, target, difference)] == [
        "Prediction",
        "Target",
        "Difference",
    ]
    np.testing.assert_allclose(prediction.array, stored.T)
    np.testing.assert_allclose(target.array, 1.01 * stored.T)
    np.testing.assert_allclose(difference.array, 0.01 * stored.T)


@pytest.mark.slow
def test_a_rendered_acoustic_snapshot_draws_the_comparison_triptych(
    acoustic_2d: Path, figures: list[Figure], tmp_path: Path
) -> None:
    """The whole path: the case's own reference sampled and drawn by `render_snapshot`."""
    render_snapshot(
        acoustic_2d, save_path=tmp_path / "snap.png", backend=MATPLOTLIB, time_index=-1
    )

    panels = panel_contents(figures[-1])
    assert all(isinstance(p, HeatmapContents) for p in panels)
    labels = [p.ylabel for p in panels]
    assert labels == ["Prediction", "Target", "Difference"]
    assert panels[0].title == "acoustic"


def test_without_the_reference_an_acoustic_snapshot_draws_the_plain_heatmap(
    acoustic_2d: Path, figures: list[Figure], tmp_path: Path
) -> None:
    render_snapshot(
        acoustic_2d,
        save_path=tmp_path / "snap.png",
        backend=MATPLOTLIB,
        time_index=-1,
        show_reference=False,
    )

    labels = [p.ylabel for p in panel_contents(figures[-1])]
    assert "Prediction" not in labels and "Target" not in labels


def test_explicit_fields_bypass_the_comparison_triptych(
    acoustic_2d: Path, figures: list[Figure], tmp_path: Path
) -> None:
    render_snapshot(
        acoustic_2d,
        save_path=tmp_path / "snap.png",
        backend=MATPLOTLIB,
        time_index=-1,
        fields=["density"],
    )

    titles = [p.title for p in panel_contents(figures[-1])]
    assert titles == ["Density"]


def test_a_snapshot_of_an_mhd_wave_compares_each_vector_with_its_reference(
    figures: list[Figure], tmp_path: Path
) -> None:
    """The reference of a vector field has its components last, and the triptych shows
    the first one beside the first component that the rollout recorded."""
    path = written_rollout(
        "compressible_mhd/alfven_wave",
        "case.discretization.spatial.grid=[16,16]",
        tmp_path=tmp_path,
        steps=40,
    )

    render_snapshot(
        path, save_path=tmp_path / "snap.png", backend=MATPLOTLIB, show_reference=True
    )

    rows = {axis.get_ylabel() for axis in figures[-1].axes}
    assert {"Prediction", "Target", "Difference"} <= rows
