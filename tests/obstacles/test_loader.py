# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The obstacles loader (`neurde.obstacles.loader`): a case's `obstacles:` list into its
link walls and its immersed obstacles, with the id each is driven and recorded by."""

from __future__ import annotations

from typing import Any

import pytest
from neurde.obstacles.loader import load_obstacles
from tests.support.contexts import CPU64

GRID = (40, 40)


def cylinder(**entry: Any) -> dict[str, Any]:
    return {
        "kind": "Cylinder",
        "enforcement": "link_wall",
        "center": [10, 10],
        "radius": 3,
        **entry,
    }


def load(*obstacles: dict[str, Any]):
    return load_obstacles(
        list(obstacles), spatial_grid=GRID, cell_size=1.0, numeric=CPU64
    )


def test_a_case_with_no_obstacles_has_none() -> None:
    for obstacles in (None, []):
        loaded = load_obstacles(
            obstacles, spatial_grid=GRID, cell_size=1.0, numeric=CPU64
        )

        assert not loaded
        assert loaded.link_walls == () and loaded.continuum_ibm == ()


def test_the_obstacles_are_split_by_how_each_is_enforced() -> None:
    loaded = load(
        cylinder(control_id="wall"),
        cylinder(control_id="marker", enforcement="continuum_ibm", ibm={}),
    )

    assert [obstacle.control_id for obstacle in loaded.link_walls] == ["wall"]
    assert [obstacle.control_id for obstacle in loaded.continuum_ibm] == ["marker"]
    assert loaded.continuum_ibm[0].geometry.control_id == "marker"


def test_load_obstacles_refuses_two_obstacles_with_one_control_id() -> None:
    """A control id names one obstacle; a link wall and an immersed obstacle may not
    share it."""
    with pytest.raises(ValueError, match="duplicate control_id"):
        load(
            cylinder(control_id="body"),
            cylinder(control_id="body", enforcement="continuum_ibm", ibm={}),
        )


def test_an_obstacle_without_an_id_is_named_for_its_kind_and_numbered_among_its_kind() -> (
    None
):
    [alone] = load(cylinder()).link_walls
    first, second = load(cylinder(), cylinder(center=[20, 20])).link_walls

    assert alone.control_id == "Cylinder"
    assert (first.control_id, second.control_id) == ("Cylinder_0", "Cylinder_1")


def test_an_obstacle_takes_its_name_as_its_id() -> None:
    [obstacle] = load(cylinder(name="piston")).link_walls

    assert (obstacle.control_id, obstacle.name) == ("piston", "piston")


def test_a_thin_wall_takes_an_id_though_it_has_no_argument_for_one() -> None:
    [wall] = load(
        {
            "kind": "RigidWall",
            "enforcement": "link_wall",
            "name": "gate",
            "control_id": "gate",
            "axis": 0,
            "position": 5,
            "start": 0,
            "end": 8,
        }
    ).link_walls

    assert wall.control_id == "gate"


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"enforcement": "link_wall"}, "requires kind"),
        ({"kind": "Cylinder"}, "requires enforcement"),
        ({"kind": "Cylinder", "enforcement": "sponge"}, "unknown enforcement 'sponge'"),
    ],
)
def test_an_entry_names_its_kind_and_how_it_is_enforced(
    entry: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load(entry)


@pytest.mark.parametrize("kind", ["Cylindre", "Path", "torch", "BaseObstacle"])
def test_a_kind_that_is_no_geometry_is_refused_naming_the_kinds(kind: str) -> None:
    """Only the geometries a case can author are kinds: a name the geometry module happens
    to import is not."""
    with pytest.raises(
        ValueError, match=rf"unknown obstacle kind '{kind}'.*'Cylinder'"
    ):
        load(cylinder(kind=kind))


def test_an_immersed_obstacle_takes_ibm_options_and_no_wall_policy() -> None:
    with pytest.raises(ValueError, match=r"takes ibm options, not a wall policy"):
        load(cylinder(enforcement="continuum_ibm", wall={"type": "solid_wall"}))


def test_a_thin_wall_cannot_be_an_immersed_obstacle() -> None:
    with pytest.raises(NotImplementedError, match="continuum IBM supports"):
        load(
            {
                "kind": "RigidWall",
                "enforcement": "continuum_ibm",
                "axis": 0,
                "position": 5,
                "start": 0,
                "end": 8,
            }
        )


@pytest.mark.parametrize(
    "entry",
    [
        {"kind": "Airfoil", "naca": "0012", "chord": 12, "leading_edge": [10, 20]},
        {"kind": "FixedEquilibriumRegion", "center": [10, 10], "radius": 3},
    ],
)
def test_an_obstacle_without_a_marker_rule_cannot_be_an_immersed_obstacle(
    entry,
) -> None:
    with pytest.raises(NotImplementedError, match="continuum IBM supports"):
        load({**entry, "enforcement": "continuum_ibm"})


def test_a_wall_policy_is_nested_or_written_at_the_top_of_the_obstacle() -> None:
    [nested] = load(cylinder(wall={"type": "link_bounce_back"})).link_walls
    [top] = load(cylinder(type="link_bounce_back")).link_walls
    [default] = load(cylinder()).link_walls

    assert nested.boundary_spec.type == top.boundary_spec.type == "link_bounce_back"
    assert default.boundary_spec.type == "solid_wall"


def test_a_thin_wall_bounces_back_unless_it_says_otherwise() -> None:
    [wall] = load(
        {
            "kind": "RigidWall",
            "enforcement": "link_wall",
            "axis": 0,
            "position": 5,
            "start": 0,
            "end": 8,
        }
    ).link_walls

    assert wall.boundary_spec.type == "link_bounce_back"


def test_a_drive_is_the_controls_and_never_reaches_the_geometry() -> None:
    """`drive` is a schedule for the obstacle that the run model collects into the
    runtime control bindings; a geometry that was handed it would refuse the
    argument."""
    [obstacle] = load(
        cylinder(drive={"center.x": {"type": "constant", "value": 1.0}})
    ).link_walls

    assert obstacle.control_id == "Cylinder"


def test_the_cells_the_obstacles_occupy_are_the_union_of_their_masks() -> None:
    walls = load(cylinder(center=[10, 10]), cylinder(center=[30, 30]))
    only = load(cylinder(control_id="marker", enforcement="continuum_ibm", ibm={}))

    solid = walls.link_wall_mask

    assert solid is not None and solid.shape == GRID
    for obstacle in walls.link_walls:
        assert bool(solid[obstacle.mask].all())
    assert int(solid.sum()) == sum(int(b.mask.sum()) for b in walls.link_walls)
    assert walls.continuum_ibm_mask is None
    assert only.link_wall_mask is None
    assert only.continuum_ibm_mask is not None
    assert bool(only.continuum_ibm_mask.equal(only.continuum_ibm[0].geometry.mask))


def test_a_case_with_no_obstacles_occupies_no_cells() -> None:
    nothing = load_obstacles(None, spatial_grid=GRID, cell_size=1.0, numeric=CPU64)

    assert nothing.link_wall_mask is None and nothing.continuum_ibm_mask is None
