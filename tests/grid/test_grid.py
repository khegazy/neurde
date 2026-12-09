# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/grid/grid.py`: the grid a model steps on.

`SpatialGrid` is what `resolve_discretization` settled for space: cell counts, lengths
and cell size in one unit system. The config the case authored is read once, by
`SpatialGrid.from_config`. `scaled` measures it in other units and leaves what carries
no unit alone.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.common.discretization import (
    DiscretizationConfig,
    resolve_discretization,
)
from neurde.grid import UNIT_LINKS, LinkFrame, SpatialGrid, discretization_attributes
from neurde.grid.time import TimeAxis
from tests.support.cases import compose_case
from tests.support.contexts import case_context, grid_config


def _resolved(
    spatial: dict[str, object], temporal: dict[str, object]
) -> DiscretizationConfig:
    return resolve_discretization(
        DiscretizationConfig.model_validate({"spatial": spatial, "temporal": temporal})
    )


def test_a_grid_holds_the_resolved_numbers() -> None:
    config = _resolved(
        {"grid": [8, 4], "resolution": 0.5, "unit": "m"},
        {"grid": 10, "resolution": 0.25, "unit": "s"},
    )
    grid = SpatialGrid.from_config(config)
    assert grid.counts == (8, 4)
    assert grid.lengths == (4.0, 2.0)
    assert grid.dx == 0.5
    assert grid.length_unit == "m"
    assert grid.D == 2
    assert grid.link_frame is UNIT_LINKS


def test_an_unresolved_config_is_refused() -> None:
    unresolved = DiscretizationConfig.model_validate(
        {"spatial": {"type": "data"}, "temporal": {"type": "data"}}
    )
    with pytest.raises(ValueError, match="resolved"):
        SpatialGrid.from_config(unresolved)


def test_the_file_record_is_what_the_config_wrote() -> None:
    """A `SpatialGrid` and a `TimeAxis` are recorded as the config wrote them."""
    config = _resolved(
        {"grid": [8, 4], "resolution": 0.5, "unit": "m"},
        {"grid": 10, "resolution": 0.25, "unit": "s"},
    )
    attributes = discretization_attributes(
        SpatialGrid.from_config(config), TimeAxis.from_config(config)
    )
    assert attributes == config.to_attr_dict()


def test_scaling_measures_lengths_in_the_new_units_and_keeps_the_rest() -> None:
    config = _resolved(
        {"grid": [8], "resolution": 0.5, "unit": "m"},
        {"grid": 10, "resolution": 0.25, "unit": "s"},
    )
    frame = LinkFrame()
    grid = SpatialGrid.from_config(config)
    lattice = SpatialGrid(
        grid.counts,
        grid.lengths,
        grid.dx,
        grid.length_unit,
        grid.spatial_type,
        grid.physical_dimension,
        link_frame=frame,
    ).scaled(length=0.5)
    assert lattice.dx == 1.0
    assert lattice.lengths == (8.0,)
    assert lattice.counts == (8,)
    assert lattice.link_frame is frame


@pytest.mark.parametrize(
    ("counts", "dx"),
    [((64,), 1.0 / 64), ((10, 12), 0.1), ((4, 5, 6), 0.25)],
    ids=("1d", "2d", "3d"),
)
def test_a_grid_knows_its_counts_spacings_and_cell_centers(
    counts: tuple[int, ...], dx: float
) -> None:
    """Every axis is `dx` wide, and its cell centres run from half a cell in to half a
    cell short of the axis' length."""
    grid = SpatialGrid.from_config(resolve_discretization(grid_config(counts, dx=dx)))

    assert grid.D == len(counts)
    assert grid.counts == counts
    assert grid.spacings == pytest.approx((dx,) * len(counts))
    for axis, count in enumerate(counts):
        centers = grid.cell_centers(
            axis, device=torch.device("cpu"), dtype=torch.float64
        )
        assert centers.shape == (count,)
        assert centers[0].item() == pytest.approx(0.5 * dx)
        assert centers[-1].item() == pytest.approx(grid.lengths[axis] - 0.5 * dx)
        assert torch.diff(centers).tolist() == pytest.approx([dx] * (count - 1))


def test_the_context_holds_a_grid_that_is_the_one_as_authored() -> None:
    ctx = case_context(compose_case("testing/minimal"))
    assert isinstance(ctx.grid, SpatialGrid)
    assert ctx.grid.case is ctx.grid


@pytest.mark.parametrize(
    ("physical_dimension", "components"),
    [(None, 2), (1, 2), (2, 2), (3, 3)],
    ids=("plain", "strip", "same", "out-of-plane"),
)
def test_a_grid_states_the_physical_dimension_and_the_components_of_a_vector(
    physical_dimension: int | None, components: int
) -> None:
    """A strip adds no component, and an out-of-plane physics adds the ones it has."""
    config = resolve_discretization(grid_config((8, 4), dx=0.5))
    grid = SpatialGrid.from_config(config, physical_dimension=physical_dimension)

    assert grid.D == 2
    assert grid.physical_dimension == (
        2 if physical_dimension is None else physical_dimension
    )
    assert grid.components == components


def test_the_physical_dimension_has_no_unit_and_survives_a_conversion() -> None:
    config = resolve_discretization(grid_config((8, 4), dx=0.5))
    grid = SpatialGrid.from_config(config, physical_dimension=1)

    lattice = grid.scaled(length=0.5)

    assert lattice.physical_dimension == 1
    assert lattice.case.physical_dimension == 1
