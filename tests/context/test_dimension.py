# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/context/dimension.py`: the physics dimension of a case.

It is authored under `physics.parameters`, else the mesh rank, and never beyond the
grid. A streaming lattice must match the mesh and a finite-volume set must cover it.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from neurde.config.common.discretization import DiscretizationConfig
from neurde.context.dimension import (
    physics_dimension,
    physics_dimension_from_case,
)
from neurde.lattice import get_velocity_set
from tests.support.assertions import present
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.contexts import case_context, run_grid

ONE_D_GRID = DiscretizationConfig.model_validate(
    {
        "spatial": {"grid": [64], "length": [1.0]},
        "temporal": {"grid": 1, "resolution": 1.0},
    }
)


def test_authored_dimension_wins() -> None:
    run_cfg = compose_case("sod/default")  # dimension: 1 on d2q16
    assert physics_dimension_from_case(run_cfg.simulation) == 1


def test_mesh_dimension_is_the_default_when_not_authored() -> None:
    run_cfg = compose_case(
        "testing/minimal", UNIT_VARIANTS["lattice"]
    )  # 2-D grid, dimension not authored
    assert present(run_cfg.simulation.physics.parameters).dimension is None
    assert physics_dimension_from_case(run_cfg.simulation) == 2


def _names_all_three(message: str, *, physics: int, lattice: int, grid: int) -> None:
    """A dimension error names the physics, the lattice and the grid, each labelled."""
    assert f"physics dimension {physics}" in message, message
    assert f"lattice D2Q9 has dimension {lattice}" in message, message
    assert f"grid has dimension {grid}" in message, message


def test_lattice_and_grid_dimensions_must_agree() -> None:
    run_cfg = compose_case(
        "testing/minimal",
        (*UNIT_VARIANTS["lattice"], "++physics.parameters.dimension=1"),
    )
    with pytest.raises(ValueError) as refused:
        physics_dimension(run_cfg.simulation, run_grid(run_cfg, ONE_D_GRID))
    _names_all_three(str(refused.value), physics=1, lattice=2, grid=1)


def test_physics_dimension_cannot_exceed_the_grid() -> None:
    run_cfg = compose_case(
        "testing/minimal",
        (*UNIT_VARIANTS["lattice"], "++physics.parameters.dimension=3"),
    )
    with pytest.raises(ValueError) as refused:
        physics_dimension(run_cfg.simulation, run_grid(run_cfg))
    _names_all_three(str(refused.value), physics=3, lattice=2, grid=2)


def test_a_physics_with_out_of_plane_components_may_exceed_the_grid() -> None:
    """``compressible_mhd`` takes ``dimension: 3`` on a 2-D grid: 3 components, 2
    axes."""
    run_cfg = compose_case(
        "testing/minimal_compressible_mhd",
        (*UNIT_VARIANTS["lattice"], "++physics.parameters.dimension=3"),
    )
    grid = run_grid(run_cfg)
    assert grid.D == 2
    assert physics_dimension(run_cfg.simulation, grid) == 3
    assert replace(grid, physical_dimension=3).components == 3


def test_a_dimension_below_the_grid_adds_no_component() -> None:
    grid = run_grid(compose_case("testing/minimal"))
    assert grid.D == 2
    assert replace(grid, physical_dimension=1).components == 2
    assert replace(grid, physical_dimension=2).components == 2


def test_one_d_physics_on_a_two_d_grid_is_allowed() -> None:
    run_cfg = compose_case(
        "testing/minimal",
        (*UNIT_VARIANTS["lattice"], "++physics.parameters.dimension=1"),
    )
    assert physics_dimension(run_cfg.simulation, run_grid(run_cfg)) == 1


def test_a_finite_volume_mesh_may_be_narrower_than_its_velocity_set() -> None:
    """A finite-volume velocity set is a quadrature, so a 1-D mesh on D2Q16 is valid."""
    run_cfg = compose_case("sod/default")
    grid = run_grid(run_cfg)
    assert (get_velocity_set(run_cfg.simulation.lattice).D, grid.D) == (2, 1)
    assert physics_dimension(run_cfg.simulation, grid) == 1


def test_the_context_states_the_dimension_once_on_its_grid() -> None:
    context = case_context(compose_case("testing/minimal", UNIT_VARIANTS["lattice"]))
    assert context.grid.physical_dimension == 2
    assert context.units.conversion.dim == context.grid.physical_dimension
    assert "dimension" not in context.physics_parameters.own_names()


def test_the_physics_dimension_is_read_off_the_case() -> None:
    run_cfg = compose_case("testing/minimal")
    assert physics_dimension_from_case(run_cfg.simulation) == len(
        present(run_cfg.simulation.discretization.spatial.grid)
    )


def test_a_macroscopic_surrogate_may_read_a_finite_volume_case() -> None:
    """It has no population to stream, so the velocity set of the case is not its
    lattice: D2Q16 on a 1-D mesh is valid."""
    run_cfg = compose_case(
        "sod/default", ["solver=surrogate", "surrogate=fno"], task="train_surrogate"
    )

    assert physics_dimension(run_cfg.simulation, run_grid(run_cfg)) == 1


def test_a_surrogate_that_predicts_populations_needs_a_lattice_that_matches_the_mesh() -> (
    None
):
    run_cfg = compose_case(
        "sod/default",
        ["solver=surrogate", "surrogate=fno", "++surrogate.dists=[F]"],
        task="train_surrogate",
    )

    with pytest.raises(ValueError, match="a streaming lattice must match the grid"):
        physics_dimension(run_cfg.simulation, run_grid(run_cfg))
