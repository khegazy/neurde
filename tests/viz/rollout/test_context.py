# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/viz/rollout/context.py`: what a rollout file must hold to be drawn, and how its
fields, slabs and time axis are read for a plot.

Convective time when the file has it (crossings are comparable across cases), else the
physical clock, and the label says which: a plot must not present seconds as crossings.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from neurde.io.rollout.read.grouped import GroupedRolloutReader
from neurde.viz.rollout.context import (
    all_plottable_fields,
    load_rollout_context,
    read_plot_time_axis,
    read_viz_field_series,
    read_viz_slab,
    resolve_plottable_fields,
)
from neurde.viz.rollout.fields import (
    TIME_CONVECTION_LABEL,
    TIME_PHYSICAL_LABEL,
    FieldPanel,
)
from neurde.viz.rollout.snapshot import build_snapshot_dict
from tests.support.rollout_files import (
    DT_PHYSICAL,
    rollout_copy,
    write_rollout,
    written_rollout,
)


def test_the_plot_axis_prefers_convection(tmp_path: Path) -> None:
    with GroupedRolloutReader.open(write_rollout(tmp_path, with_convection=True)) as r:
        values, label = read_plot_time_axis(r)

    assert label == TIME_CONVECTION_LABEL
    assert values[1] == pytest.approx(0.1)


def test_the_plot_axis_labels_the_physical_fallback(tmp_path: Path) -> None:
    with GroupedRolloutReader.open(write_rollout(tmp_path, with_convection=False)) as r:
        values, label = read_plot_time_axis(r)

    assert label == TIME_PHYSICAL_LABEL
    assert values[1] == pytest.approx(DT_PHYSICAL)


def test_a_one_dimensional_context_has_one_axis(sod_1d: Path) -> None:
    with GroupedRolloutReader.open(sod_1d) as reader:
        ctx = load_rollout_context(reader)

    assert (ctx.dimension, ctx.grid.D, ctx.n_times) == (1, 1, 3)
    assert ctx.grid.counts[0] == 64


def test_the_context_and_the_snapshot_name_the_group_of_the_file(sod_1d: Path) -> None:
    with GroupedRolloutReader.open(sod_1d) as reader:
        ctx = load_rollout_context(reader)
        snap = build_snapshot_dict(reader, time_index=0)
        group = reader.meta().reference.group

    assert group == "sod"
    assert ctx.group == snap["group"] == group
    assert "case" not in snap


def test_a_strip_that_declares_dimension_one_is_drawn_on_its_first_axis(
    sod_strip: Path,
) -> None:
    with GroupedRolloutReader.open(sod_strip) as reader:
        ctx = load_rollout_context(reader)

    assert (ctx.dimension, ctx.grid.D) == (1, 1)
    assert ctx.grid.counts[0] == 32


def test_a_strip_reads_as_the_line_through_its_middle_row(sod_strip: Path) -> None:
    with GroupedRolloutReader.open(sod_strip) as reader:
        ctx = load_rollout_context(reader)
        raw = reader.read_field_series("density")
        series = read_viz_field_series(reader, "density", ctx)
        slab = read_viz_slab(reader, "density", 1, ctx)

    assert raw.shape == (3, 32, 4)
    np.testing.assert_array_equal(series, raw[:, :, 2])
    np.testing.assert_array_equal(slab, raw[1, :, 2])


def test_two_dimensional_slabs_are_read_in_display_order(lbm_2d: Path) -> None:
    """Disk ``(nx, ny)`` is displayed ``(ny, nx)``, ``(0, 0)`` staying the lower
    left."""
    with GroupedRolloutReader.open(lbm_2d) as reader:
        ctx = load_rollout_context(reader)
        raw = reader.read_slab("density", 0)
        slab = read_viz_slab(reader, "density", 0, ctx)
        series = read_viz_field_series(reader, "density", ctx)

    assert raw.shape == (6, 4)
    np.testing.assert_array_equal(slab, raw.T)
    assert series.shape == (3, 4, 6)


def test_a_compressed_rollout_is_drawn_like_any_other(tmp_path: Path) -> None:
    path = written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[6,4]",
        tmp_path=tmp_path,
        steps=2,
        io={"compression": "blosc2"},
    )

    with GroupedRolloutReader.open(path) as reader:
        ctx = load_rollout_context(reader)
        series = reader.read_field_series("density")

    assert (ctx.grid.D, ctx.n_times) == (2, 2)
    assert series.shape == (2, 6, 4)


@pytest.mark.parametrize(
    ("observables", "dimension", "panels"),
    [
        pytest.param(
            ("density", "velocity", "temperature"),
            2,
            (("density", 0), ("velocity", 0), ("velocity", 1), ("temperature", 0)),
            id="lbm-2d-splits-the-velocity",
        ),
        pytest.param(
            ("density", "velocity", "temperature"),
            3,
            (
                ("density", 0),
                ("velocity", 0),
                ("velocity", 1),
                ("velocity", 2),
                ("temperature", 0),
            ),
            id="lbm-3d-has-three-components",
        ),
        pytest.param(
            ("density", "velocity"),
            1,
            (("density", 0), ("velocity", 0)),
            id="1d-velocity-is-one-panel",
        ),
        pytest.param(
            ("height", "velocity", "temperature"),
            2,
            (("height", 0), ("velocity", 0), ("velocity", 1), ("temperature", 0)),
            id="shallow-water-height",
        ),
        pytest.param(
            ("density", "velocity", "magnetic_field", "temperature"),
            2,
            (
                ("density", 0),
                ("velocity", 0),
                ("velocity", 1),
                ("magnetic_field", 0),
                ("magnetic_field", 1),
                ("temperature", 0),
            ),
            id="mhd-splits-the-field",
        ),
    ],
)
def test_the_stored_observables_expand_to_one_panel_per_component(
    observables: tuple[str, ...], dimension: int, panels: tuple[tuple[str, int], ...]
) -> None:
    expanded = all_plottable_fields(observables, dimension=dimension)

    assert expanded == tuple(FieldPanel(name, channel) for name, channel in panels)


def test_a_rollout_without_recorded_geometry_masks_cannot_be_drawn(
    tmp_path: Path,
) -> None:
    """The grouped writer of `write_rollout` records no ``geometry/masks``."""
    path = write_rollout(tmp_path, with_convection=False)

    with (
        GroupedRolloutReader.open(path) as reader,
        pytest.raises(KeyError, match="geometry/masks"),
    ):
        load_rollout_context(reader)


@pytest.mark.parametrize(
    ("fixture", "fields"),
    [
        pytest.param(
            "lbm_2d",
            (
                FieldPanel("density"),
                FieldPanel("velocity", 0),
                FieldPanel("velocity", 1),
                FieldPanel("momentum_density", 0),
                FieldPanel("momentum_density", 1),
                FieldPanel("pressure"),
                FieldPanel("temperature"),
            ),
            id="lbm",
        ),
        pytest.param(
            "mhd_2d",
            (
                FieldPanel("density"),
                FieldPanel("velocity", 0),
                FieldPanel("velocity", 1),
                FieldPanel("magnetic_field", 0),
                FieldPanel("magnetic_field", 1),
                FieldPanel("current", 0),
                FieldPanel("divergence_b"),
            ),
            id="mhd",
        ),
        pytest.param(
            "swe_2d",
            (
                FieldPanel("height"),
                FieldPanel("velocity", 0),
                FieldPanel("velocity", 1),
            ),
            id="shallow-water",
        ),
    ],
)
def test_the_default_panels_follow_what_the_physics_stores(
    request: pytest.FixtureRequest, fixture: str, fields: tuple[FieldPanel, ...]
) -> None:
    path: Path = request.getfixturevalue(fixture)

    with GroupedRolloutReader.open(path) as reader:
        ctx = load_rollout_context(reader)
        panels = resolve_plottable_fields(
            None,
            dimension=ctx.dimension,
            observable_names=ctx.observable_names,
            reader=reader,
            discretization=ctx.discretization,
        )

    assert panels == fields


def resolved(path: Path, fields: list[str] | None) -> tuple[FieldPanel, ...]:
    with GroupedRolloutReader.open(path) as reader:
        ctx = load_rollout_context(reader)
        return resolve_plottable_fields(
            fields,
            dimension=ctx.dimension,
            observable_names=ctx.observable_names,
            reader=reader,
            discretization=ctx.discretization,
        )


def test_a_requested_field_the_file_does_not_record_is_refused_with_what_it_has(
    lbm_2d: Path,
) -> None:
    with pytest.raises(ValueError, match="magnetic_field") as refused:
        resolved(lbm_2d, ["density", "magnetic_field"])

    assert "available" in str(refused.value)
    assert "pressure" in str(refused.value)


def test_the_gradient_of_a_field_the_file_does_not_record_is_refused() -> None:
    with pytest.raises(ValueError, match="'height'.*available"):
        resolve_plottable_fields(
            ["grad:height"], dimension=2, observable_names=("density", "velocity")
        )


def isothermal_copy(path: Path, tmp_path: Path) -> Path:
    """The rollout with its temperature stored as the constant ``(1, 1)`` slab an
    isothermal physics writes."""
    copy = rollout_copy(path, tmp_path / "isothermal.h5")
    with h5py.File(copy, "a") as handle:
        n_times = handle["observables/temperature"].shape[0]
        del handle["observables/temperature"]
        handle.create_dataset("observables/temperature", data=np.ones((n_times, 1, 1)))
    return copy


def test_a_requested_field_that_is_not_on_the_grid_is_refused_with_what_is_drawable(
    lbm_2d: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="temperature") as refused:
        resolved(isothermal_copy(lbm_2d, tmp_path), ["density", "temperature"])

    assert "density" in str(refused.value).split("available")[1]


def test_a_gradient_of_a_field_that_is_not_on_the_grid_is_refused(
    lbm_2d: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="grad_temperature"):
        resolved(isothermal_copy(lbm_2d, tmp_path), ["grad:temperature"])


def test_without_a_request_a_field_that_is_not_on_the_grid_is_left_out_silently(
    lbm_2d: Path, tmp_path: Path
) -> None:
    panels = resolved(isothermal_copy(lbm_2d, tmp_path), None)

    assert FieldPanel("temperature") not in panels
    assert FieldPanel("density") in panels


def test_gradient_panels_resolve_in_the_order_requested(lbm_2d: Path) -> None:
    panels = resolved(lbm_2d, ["pressure", "grad:density", "velocity", "grad:pressure"])

    assert panels == (
        FieldPanel("pressure"),
        FieldPanel("density", derivative="gradient_magnitude"),
        FieldPanel("velocity", 0),
        FieldPanel("velocity", 1),
        FieldPanel("pressure", derivative="gradient_magnitude"),
    )
