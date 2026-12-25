# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`DiscretizationConfig` and its spatial / temporal halves: `resolve`, `from_config`,
`derived`, the `optimal` block, and `resolve_discretization`, on real config objects."""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given
from neurde.config.common.discretization import (
    DiscretizationConfig,
    SpatialDiscretizationConfig,
    TemporalDiscretizationConfig,
    resolve_discretization,
)
from neurde.config.simulation_models import SimulationConfig
from pydantic import ValidationError
from tests.support import strategies as st_k
from tests.support.cases import UNIT_VARIANTS, compose_case

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

DATA_SPATIAL = SpatialDiscretizationConfig(grid=[100, 50], resolution=0.5)
DATA_TEMPORAL = TemporalDiscretizationConfig(grid=200, resolution=0.01)
DATA_DISC = DiscretizationConfig(spatial=DATA_SPATIAL, temporal=DATA_TEMPORAL)


# ---------------------------------------------------------------------------
# SpatialDiscretizationConfig.resolve
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("axis", "data"),
    [
        pytest.param(SpatialDiscretizationConfig, DATA_SPATIAL, id="spatial"),
        pytest.param(TemporalDiscretizationConfig, DATA_TEMPORAL, id="temporal"),
    ],
)
def test_type_data_returns_a_copy_of_the_data_axis(axis, data) -> None:
    result = axis(type="data").resolve(data)
    assert result.grid == data.grid
    assert result.resolution == data.resolution
    assert result is not data


def test_spatial_type_provided_grid_and_resolution():
    cfg = SpatialDiscretizationConfig(type="provided", grid=[64, 32], resolution=1.0)
    result = cfg.resolve(DATA_SPATIAL)
    assert result.grid == [64, 32]
    assert result.resolution == pytest.approx(1.0)
    assert result.length == pytest.approx([64.0, 32.0])


def test_temporal_type_provided_all_fields():
    cfg = TemporalDiscretizationConfig(type="provided", grid=500, resolution=0.002)
    result = cfg.resolve(DATA_TEMPORAL)
    assert result.grid == 500
    assert result.resolution == pytest.approx(0.002)


@pytest.mark.parametrize(
    ("axis", "data", "resolution"),
    [
        pytest.param(SpatialDiscretizationConfig, DATA_SPATIAL, 2.0, id="spatial"),
        pytest.param(TemporalDiscretizationConfig, DATA_TEMPORAL, 0.005, id="temporal"),
    ],
)
def test_type_provided_partial_fills_the_rest_from_the_data_axis(
    axis, data, resolution
) -> None:
    result = axis(type="provided", resolution=resolution).resolve(data)
    assert result.grid == data.grid
    assert result.resolution == pytest.approx(resolution)


def test_spatial_type_optimal_is_not_an_axis_type():
    """An optimal grid is asked for with the `optimal:` block, never per axis."""
    with pytest.raises(ValidationError):
        SpatialDiscretizationConfig.model_validate(
            {"type": "optimal", "resolution": 0.25}
        )


# ---------------------------------------------------------------------------
# DiscretizationConfig.from_config
# ---------------------------------------------------------------------------


def test_from_config_returns_none_when_absent():
    assert DiscretizationConfig.from_config(None) is None
    assert DiscretizationConfig.from_config({}) is None


# ---------------------------------------------------------------------------
# DiscretizationConfig.resolve
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spatial", "spatial_resolution"),
    [
        pytest.param(SpatialDiscretizationConfig(type="data"), None, id="both_data"),
        pytest.param(
            SpatialDiscretizationConfig(type="provided", resolution=1.0),
            1.0,
            id="spatial_provided_temporal_data",
        ),
    ],
)
def test_resolve_fills_the_data_axes_from_the_data_discretization(
    spatial: SpatialDiscretizationConfig, spatial_resolution: float | None
) -> None:
    cfg = DiscretizationConfig(
        spatial=spatial, temporal=TemporalDiscretizationConfig(type="data")
    )
    result = cfg.resolve(DATA_DISC)
    expected = (
        DATA_DISC.spatial.resolution
        if spatial_resolution is None
        else spatial_resolution
    )
    assert result.spatial.resolution == pytest.approx(expected)
    assert result.spatial.grid == DATA_DISC.spatial.grid
    assert result.temporal.resolution == DATA_DISC.temporal.resolution


# ---------------------------------------------------------------------------
# DiscretizationConfig.derived
# ---------------------------------------------------------------------------


def test_derived_none_config_returns_resolved_derive_from():
    result = DiscretizationConfig.derived(None, DATA_DISC)
    assert isinstance(result, DiscretizationConfig)
    assert result.spatial.grid == DATA_DISC.spatial.grid
    assert result.temporal.grid == DATA_DISC.temporal.grid


BOTH_DATA = DiscretizationConfig(
    spatial=SpatialDiscretizationConfig(type="data"),
    temporal=TemporalDiscretizationConfig(type="data"),
)


def test_derived_both_data_yields_provided_axes_copied_from_the_source() -> None:
    result = DiscretizationConfig.derived(BOTH_DATA, DATA_DISC)
    assert result is not DATA_DISC
    assert result.spatial.type == "provided"
    assert result.temporal.type == "provided"
    assert result.spatial.grid == DATA_DISC.spatial.grid
    assert result.spatial.resolution == pytest.approx(DATA_DISC.spatial.resolution)
    assert result.temporal.grid == DATA_DISC.temporal.grid
    assert result.temporal.resolution == pytest.approx(DATA_DISC.temporal.resolution)


def test_derived_provided_full_values_ignores_derive_from():
    cfg = DiscretizationConfig(
        spatial=SpatialDiscretizationConfig(
            type="provided", grid=[32, 32], resolution=2.0
        ),
        temporal=TemporalDiscretizationConfig(
            type="provided", grid=100, resolution=0.1
        ),
    )
    result = DiscretizationConfig.derived(cfg, DATA_DISC)
    assert result.spatial.grid == [32, 32]
    assert result.spatial.resolution == pytest.approx(2.0)
    assert result.temporal.grid == 100
    assert result.temporal.resolution == pytest.approx(0.1)


def test_derived_provided_partial_fills_from_derive_from():
    cfg = DiscretizationConfig(
        spatial=SpatialDiscretizationConfig(type="provided", resolution=1.0),
        temporal=TemporalDiscretizationConfig(type="provided", resolution=0.005),
    )
    result = DiscretizationConfig.derived(cfg, DATA_DISC)
    assert result.spatial.resolution == pytest.approx(1.0)
    assert result.spatial.grid == DATA_DISC.spatial.grid
    assert result.temporal.resolution == pytest.approx(0.005)
    assert result.temporal.grid == DATA_DISC.temporal.grid


def test_derived_mixed_data_and_provided():
    cfg = DiscretizationConfig(
        spatial=SpatialDiscretizationConfig(type="data"),
        temporal=TemporalDiscretizationConfig(
            type="provided", grid=50, resolution=0.02
        ),
    )
    result = DiscretizationConfig.derived(cfg, DATA_DISC)
    assert result.spatial.type == "provided"
    assert result.spatial.grid == DATA_DISC.spatial.grid
    assert result.temporal.grid == 50
    assert result.temporal.resolution == pytest.approx(0.02)


def test_optimal_block_lets_the_case_omit_the_derived_axes():
    cfg = DiscretizationConfig.model_validate(
        {"optimal": {"tau_target": 0.7}, "temporal": {"length": 2.0}}
    )
    assert cfg.optimal is not None and cfg.optimal.tau_target == 0.7
    assert cfg.spatial.grid is None
    assert cfg.temporal.length == 2.0


def test_resolve_discretization_refuses_an_optimal_case_without_a_grid():
    """A run that meets an optimal case the app never processed says what to run."""
    cfg = DiscretizationConfig.model_validate({"optimal": {}})
    with pytest.raises(ValueError, match="neurde.apps.optimize_grid"):
        resolve_discretization(cfg)


def test_optimal_block_rejects_adaptive_time():
    with pytest.raises(ValidationError, match="adaptive"):
        DiscretizationConfig.model_validate(
            {"optimal": {}, "temporal": {"type": "adaptive", "length": 1.0}}
        )


def test_resolve_discretization_keeps_the_optimal_block_once_derived():
    """After the compose step fills the axes, the block still marks the case."""
    cfg = DiscretizationConfig.model_validate(
        {
            "optimal": {},
            "spatial": {"grid": [8, 8], "resolution": 0.125},
            "temporal": {"grid": 10, "resolution": 0.1},
        }
    )
    result = resolve_discretization(cfg)
    assert result.spatial.grid == [8, 8]
    assert result.optimal is not None


def test_resolve_discretization_requires_spatial_grid():
    cfg = DiscretizationConfig(
        spatial=SpatialDiscretizationConfig(type="provided", resolution=1.0),
        temporal=TemporalDiscretizationConfig(type="provided", grid=10, resolution=0.1),
    )
    with pytest.raises(ValueError, match="spatial.grid"):
        resolve_discretization(cfg)


def test_resolve_discretization_requires_a_temporal_grid_unless_the_axis_is_adaptive():
    """The gate is the only check: code after it reads ``temporal.require_grid()``."""
    space = SpatialDiscretizationConfig(type="provided", grid=[8, 8], resolution=0.125)
    fixed = DiscretizationConfig(
        spatial=space,
        temporal=TemporalDiscretizationConfig(type="provided", resolution=0.1),
    )
    with pytest.raises(ValueError, match="needs a temporal grid"):
        resolve_discretization(fixed)

    adaptive = DiscretizationConfig(
        spatial=space,
        temporal=TemporalDiscretizationConfig(type="adaptive", length=1.0, unit="-"),
    )
    assert resolve_discretization(adaptive).temporal.grid is None


# ---------------------------------------------------------------------------
# Adaptive time, and the unit an axis inherits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bound",
    [
        pytest.param({"grid": 1000, "unit": "-"}, id="grid_bound"),
        pytest.param({"length": 2.5, "unit": "s"}, id="length_bound"),
    ],
)
def test_temporal_adaptive_is_accepted_with_a_bound_and_no_resolution(bound):
    cfg = TemporalDiscretizationConfig(type="adaptive", **bound)
    assert cfg.type == "adaptive"
    assert cfg.resolution is None  # filled per-step at runtime


def test_temporal_adaptive_requires_grid_or_length():
    with pytest.raises(ValueError, match="adaptive.*requires"):
        TemporalDiscretizationConfig(type="adaptive", unit="-")


def test_temporal_resolution_refuses_a_list_of_steps():
    with pytest.raises(ValueError, match="resolution"):
        TemporalDiscretizationConfig.model_validate(
            {"type": "adaptive", "grid": 3, "resolution": [0.1, 0.12, 0.08]}
        )


@pytest.mark.parametrize(
    ("axis", "data", "unit"),
    [
        pytest.param(
            SpatialDiscretizationConfig,
            SpatialDiscretizationConfig(grid=[8, 8], resolution=1.0, unit="m"),
            "m",
            id="spatial",
        ),
        pytest.param(
            TemporalDiscretizationConfig,
            TemporalDiscretizationConfig(grid=10, resolution=0.1, unit="s"),
            "s",
            id="temporal",
        ),
    ],
)
def test_resolve_inherits_the_unit_from_the_data_axis(axis, data, unit) -> None:
    assert axis(type="data").resolve(data).unit == unit


# ---------------------------------------------------------------------------
# A case's spatial block must state its domain length
# ---------------------------------------------------------------------------


def test_the_parser_refuses_a_spatial_block_with_no_length() -> None:
    """A case whose domain length cannot be known before a grid exists is refused."""
    case = compose_case("testing/minimal", UNIT_VARIANTS["lattice"]).simulation
    discretization = DiscretizationConfig(
        spatial=SpatialDiscretizationConfig(grid=[10, 20]),
        temporal=case.discretization.temporal,
    )

    fields: dict[str, Any] = {**dict(case), "discretization": discretization}

    with pytest.raises(ValidationError, match="length"):
        SimulationConfig(**fields)


@pytest.mark.property
@given(grid=st_k.grid_sizes(), resolution=st_k.resolutions())
def test_the_parser_derives_the_length_from_grid_and_resolution(
    grid: list[int], resolution: float
) -> None:
    spatial = SpatialDiscretizationConfig(grid=grid, resolution=resolution)

    assert spatial.length == pytest.approx(
        [cells * resolution for cells in grid], rel=1e-14
    )


def test_an_unresolved_spatial_block_refuses_to_give_its_grid() -> None:
    spatial = SpatialDiscretizationConfig(type="data")

    with pytest.raises(ValueError, match="no grid"):
        spatial.require_grid()


def test_a_resolved_spatial_block_gives_its_grid() -> None:
    assert DATA_SPATIAL.require_grid() == [100, 50]


# ---------------------------------------------------------------------------
# Three stated values are one grid
# ---------------------------------------------------------------------------


def test_three_stated_spatial_values_must_describe_one_grid() -> None:
    SpatialDiscretizationConfig(grid=[10], length=[5.0], resolution=0.5)

    with pytest.raises(ValidationError, match="describe different grids"):
        SpatialDiscretizationConfig(grid=[10], length=[5.0], resolution=1.0)


def test_three_stated_temporal_values_must_describe_one_run() -> None:
    TemporalDiscretizationConfig(grid=10, length=5.0, resolution=0.5)

    with pytest.raises(ValidationError, match="describe different runs"):
        TemporalDiscretizationConfig(grid=10, length=5.0, resolution=1.0)


def test_a_cell_size_change_moves_the_domain_with_it() -> None:
    spatial = SpatialDiscretizationConfig(grid=[10, 4], resolution=1.0)

    spatial.set_resolution(0.5)

    assert spatial.length == [5.0, 2.0]
    SpatialDiscretizationConfig.model_validate(spatial.model_dump())


def test_a_step_change_moves_a_fixed_runs_duration_and_not_an_adaptive_one() -> None:
    fixed = TemporalDiscretizationConfig(grid=10, resolution=0.5)
    fixed.set_steps(4)
    assert fixed.length == 2.0
    fixed.set_resolution(0.25)
    assert fixed.length == 1.0

    adaptive = TemporalDiscretizationConfig(type="adaptive", grid=100, length=2.0)
    adaptive.set_steps(7)
    assert (adaptive.grid, adaptive.length) == (7, 2.0)


def test_a_derived_grid_covers_its_whole_cells_not_the_length_asked_for() -> None:
    """The derivation rounds the cell count of every axis, so a side that is not a whole
    number of its cells is the whole cells (square cells matter more than 0.3 % of a
    domain)."""
    disc = DiscretizationConfig.model_validate(
        {
            "optimal": {},
            "spatial": {
                "grid": [319, 150],
                "resolution": 320 / 319,
                "length": [320, 150],
            },
        }
    )

    assert disc.spatial.length == pytest.approx([320.0, 150 * 320 / 319])


def test_a_grid_override_on_a_finite_volume_case_must_keep_its_cells_square() -> None:
    compose_case("sod/default", ["discretization.spatial.grid=[64]"])
    with pytest.raises(ValidationError, match="Non-uniform resolution"):
        compose_case(
            "testing/finite_volume_2d_uniform",
            ["discretization.spatial.grid=[8,6]"],
        )


@pytest.mark.parametrize(
    ("model", "block"),
    [
        pytest.param(
            SpatialDiscretizationConfig,
            {"grid": [8, 4], "resolution": 0.5, "resolutoin": 2},
            id="spatial",
        ),
        pytest.param(
            TemporalDiscretizationConfig,
            {"grid": 10, "resolution": 0.1, "resolutoin": 2},
            id="temporal",
        ),
    ],
)
def test_an_axis_refuses_a_misspelt_key(model, block) -> None:
    with pytest.raises(ValidationError, match="resolutoin"):
        model(**block)


def test_a_discretization_refuses_a_misspelt_block() -> None:
    with pytest.raises(ValidationError, match="spacial"):
        DiscretizationConfig.model_validate(
            {"spacial": {}, "spatial": {"grid": [8], "resolution": 1.0}, "temporal": {}}
        )
