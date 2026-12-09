# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What the 2-D scalar heatmap shows: `neurde/viz/figures/build/heatmap.py`.

A slab ``(ny, nx)`` is one heatmap panel as given (first axis vertical, increasing
upward), ranged between its raw minimum and maximum, with the boundary layers over it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
import torch
from neurde.io.rollout.geometry_metadata import (
    BoundaryDisplayStyle,
    BoundaryOverlay,
    RecordingOverlayLayer,
)
from neurde.solver.lbm.boundaries.walls.conditions.momentum import (
    StationaryNoSlip,
)
from neurde.viz.figures.build.heatmap import (
    heatmap_figure,
    prepare_boundary_overlays,
    prepare_scalar_heatmap_array,
)
from neurde.viz.figures.spec import HeatmapPanel

NY, NX = 3, 4
SLAB = np.arange(NY * NX, dtype=np.float64).reshape(NY, NX) ** 2

SURFACE = BoundaryOverlay(
    mask=torch.tensor([[True] * NX, [False] * NX, [False] * NX]),
    style=StationaryNoSlip.DISPLAY,
    kind="surface",
)
INTERIOR = BoundaryOverlay(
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


def the_panel(
    field: np.ndarray | torch.Tensor,
    *,
    title: str = "",
    overlays: Sequence[BoundaryOverlay] | None = None,
) -> HeatmapPanel:
    (row,) = heatmap_figure(field, title=title, overlays=overlays).grid
    (panel,) = row
    assert isinstance(panel, HeatmapPanel)
    return panel


# --- the slab ------------------------------------------------------------------------


def test_a_heatmap_is_one_panel_of_the_slab_as_given_with_a_title() -> None:
    panel = the_panel(SLAB, title="iters")

    np.testing.assert_array_equal(panel.values, SLAB)
    assert panel.title == "iters"
    assert panel.scale.cmap == "viridis"


def test_a_heatmap_collapses_a_batch_and_channel_axis_to_the_slab() -> None:
    panel = the_panel(torch.tensor(SLAB, dtype=torch.float64).reshape(1, 1, NY, NX))

    np.testing.assert_array_equal(panel.values, SLAB)


def test_the_heatmap_cells_are_centred_on_the_integer_indices() -> None:
    panel = the_panel(SLAB)

    np.testing.assert_array_equal(panel.x_edges, np.arange(NX + 1) - 0.5)
    np.testing.assert_array_equal(panel.y_edges, np.arange(NY + 1) - 0.5)


def test_the_heatmap_colour_range_is_the_raw_minimum_and_maximum() -> None:
    scale = the_panel(SLAB).scale

    assert (scale.vmin, scale.vmax) == (SLAB.min(), SLAB.max())


def test_a_field_is_squeezed_to_a_slab_or_cut_at_its_mid_plane() -> None:
    field = torch.arange(24, dtype=torch.float32).reshape(1, 1, 3, 2, 4)

    arr = prepare_scalar_heatmap_array(field)

    assert arr.shape == (2, 4)
    np.testing.assert_array_equal(arr, torch.arange(24).reshape(3, 2, 4)[1].numpy())


def test_a_one_dimensional_field_is_one_row() -> None:
    arr = prepare_scalar_heatmap_array(torch.arange(5, dtype=torch.float32))

    assert arr.shape == (1, 5)


def test_a_single_value_is_not_a_slab_and_is_refused() -> None:
    with pytest.raises(ValueError, match="2D heatmap"):
        prepare_scalar_heatmap_array(torch.ones(1))


# --- figure size ---------------------------------------------------------------------


def test_overlays_make_room_for_a_legend_beside_the_heatmap() -> None:
    plain = heatmap_figure(SLAB).size
    with_overlay = heatmap_figure(SLAB, overlays=[SURFACE]).size

    assert with_overlay[0] > plain[0]
    assert with_overlay[1] == plain[1]


# --- boundary layers -----------------------------------------------------------------


def test_each_overlay_is_a_tint_layer_of_its_mask_and_style() -> None:
    panel = the_panel(SLAB, overlays=[SURFACE, INTERIOR])

    surface, interior = panel.overlays
    np.testing.assert_array_equal(surface.mask, SURFACE.mask.numpy())
    np.testing.assert_array_equal(interior.mask, INTERIOR.mask.numpy())
    assert (surface.label, surface.color) == (
        StationaryNoSlip.DISPLAY.label,
        StationaryNoSlip.DISPLAY.color,
    )
    assert (surface.alpha, interior.alpha) == (0.40, 0.28)
    assert (interior.label, interior.color, interior.hatch) == (
        "fixed eq. interior",
        "#B279A2",
        "..",
    )


def test_the_legend_lists_each_layer_style_once() -> None:
    second = BoundaryOverlay(
        mask=torch.tensor([[False] * NX, [False] * NX, [True] * NX]),
        style=StationaryNoSlip.DISPLAY,
        kind="surface",
    )

    spec = heatmap_figure(SLAB, overlays=[SURFACE, second, INTERIOR])

    assert [e.label for e in spec.legend] == [
        StationaryNoSlip.DISPLAY.label,
        "fixed eq. interior",
    ]
    assert [e.hatch for e in spec.legend] == [StationaryNoSlip.DISPLAY.hatch, ".."]
    assert len(the_panel(SLAB, overlays=[SURFACE, second]).overlays) == 2


def test_a_heatmap_without_overlays_has_no_legend() -> None:
    assert heatmap_figure(SLAB).legend == ()


def test_layers_with_an_empty_mask_are_dropped() -> None:
    empty = torch.zeros(4, 5, dtype=torch.bool)
    filled = torch.zeros(4, 5, dtype=torch.bool)
    filled[1:3, 2:4] = True
    layers = [
        BoundaryOverlay(
            mask=empty,
            style=BoundaryDisplayStyle(key="a", label="a", color="#000000"),
            kind="surface",
        ),
        BoundaryOverlay(mask=filled, style=StationaryNoSlip.DISPLAY, kind="surface"),
    ]

    prepared = prepare_boundary_overlays(layers, shape=(4, 5))

    assert [layer.key for layer in prepared] == [StationaryNoSlip.DISPLAY.key]
    np.testing.assert_array_equal(prepared[0].mask, filled.numpy())


def test_a_mask_of_another_shape_than_the_heatmap_is_refused() -> None:
    layer = BoundaryOverlay(
        mask=torch.ones(3, 3, dtype=torch.bool),
        style=StationaryNoSlip.DISPLAY,
        kind="surface",
    )

    with pytest.raises(ValueError, match="does not match"):
        prepare_boundary_overlays([layer], shape=(4, 5))


def test_a_layer_of_an_unknown_type_is_refused_by_name() -> None:
    with pytest.raises(TypeError, match="not dict"):
        prepare_boundary_overlays(
            [{"mask": np.ones((4, 5))}],  # ty: ignore[invalid-argument-type]  # a wrong type on purpose
            shape=(4, 5),
        )


def test_a_recorded_overlay_layer_is_prepared_like_a_live_one() -> None:
    mask = np.zeros((4, 5), dtype=np.uint8)
    mask[0] = 1
    layer = RecordingOverlayLayer(
        mask=mask,
        key="wall",
        label="no-slip wall",
        color="#7F7F7F",
        hatch="",
        kind="surface",
        fill_interior=False,
    )

    (prepared,) = prepare_boundary_overlays([layer], shape=(4, 5))

    assert prepared.mask.dtype == np.bool_
    assert prepared.mask[0].all() and not prepared.mask[1:].any()
    assert (prepared.key, prepared.label, prepared.color) == (
        "wall",
        "no-slip wall",
        "#7F7F7F",
    )
    assert prepared.hatch is None


def test_a_mask_stored_as_numbers_is_inside_above_one_half_only() -> None:
    mask = np.zeros((4, 5))
    mask[0] = 0.5
    mask[1] = 0.6
    layer = RecordingOverlayLayer(
        mask=mask,
        key="wall",
        label="wall",
        color="#7F7F7F",
        hatch="",
        kind="surface",
        fill_interior=False,
    )

    (prepared,) = prepare_boundary_overlays([layer], shape=(4, 5))

    assert prepared.mask[1].all()
    assert not prepared.mask[0].any() and not prepared.mask[2:].any()
