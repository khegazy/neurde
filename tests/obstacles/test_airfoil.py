# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``Airfoil`` geometry (`neurde/obstacles/geometry.py`): the mask of a NACA section.

The oracle for the mask is an independent point-in-polygon test of the closed-form
4-digit outline, written out here, and the cell counts that follow from the analytic
area of the section.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch
from matplotlib.path import Path as PolygonPath
from neurde.config.common.walls import WallConditionConfig
from neurde.obstacles.geometry import Airfoil
from neurde.obstacles.loader import load_obstacles
from neurde.obstacles.naca import FourDigitThickness
from tests.support.contexts import CPU64

WALL = WallConditionConfig(type="solid_wall")


def airfoil(grid, chord, leading_edge, naca="0012", **kwargs) -> Airfoil:
    return Airfoil(naca, chord, leading_edge, grid, CPU64, WALL, **kwargs)


def four_digit_mask(
    grid, chord, leading_edge, thickness=0.12, points=1200, angle=0.0, min_cells=2
):
    """
    An independent mask of a symmetric 4-digit section at cell centres.

    The pitch turns the section about the quarter chord, nose up for a flow along +x.
    """
    x = np.linspace(0.0, 1.0, points)
    half = (
        5.0
        * thickness
        * (
            0.2969 * np.sqrt(x)
            - 0.1260 * x
            - 0.3516 * x**2
            + 0.2843 * x**3
            - 0.1015 * x**4
        )
    )
    outline = np.vstack(
        [np.column_stack([x, -half]), np.column_stack([x[::-1], half[::-1]])]
    )
    outline = (outline - [0.25, 0.0]) * chord
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    turn = np.array([[c, s], [-s, c]])
    outline = outline @ turn.T + np.asarray(leading_edge) + [0.25 * chord, 0.0]
    gx, gy = np.meshgrid(*(np.arange(n) for n in grid), indexing="ij")
    inside = PolygonPath(outline).contains_points(
        np.column_stack([gx.ravel(), gy.ravel()])
    )
    mask = inside.reshape(grid)
    mask[mask.sum(axis=1) < min_cells, :] = False
    mask[:, mask.sum(axis=0) < min_cells] = False
    return mask


def polygon_area(outline: np.ndarray) -> float:
    x, y = outline[:, 0], outline[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def staircase_bound(outline: np.ndarray) -> float:
    """
    Three standard deviations of the cell count's error against the area.

    Each cell that the outline crosses is wrong by a uniform offset of one cell in
    ``[-1/2, 1/2]``, with a standard deviation of ``1 / sqrt(12)``. The number of cells
    that the outline crosses is about its length.
    """
    length = float(
        np.linalg.norm(np.diff(outline, axis=0, append=outline[:1]), axis=1).sum()
    )
    return 3.0 * math.sqrt(length / 12.0)


# ---------------------------------------------------------------- the mask


@pytest.mark.parametrize("min_cells", [1, 2])
@pytest.mark.parametrize("angle", [0.0, 7.0, -12.0])
@pytest.mark.parametrize(
    ("grid", "chord"), [((210, 120), 30), ((420, 240), 60), ((1050, 600), 150)]
)
def test_the_mask_is_the_cells_inside_the_outline(
    grid, chord, angle, min_cells
) -> None:
    edge = [grid[0] / 3, (grid[1] - 1) / 2 + 0.3]

    mask = airfoil(
        grid, chord, edge, angle_of_attack_deg=angle, min_section_cells=min_cells
    ).mask.numpy()

    assert (
        mask == four_digit_mask(grid, chord, edge, angle=angle, min_cells=min_cells)
    ).all()
    assert mask.any()


def test_the_cell_count_is_the_area_of_the_section_in_cells() -> None:
    """A 0012 section of chord C has the area 0.08221 C^2, the integral of its
    thickness."""
    chord = 300.0
    body = airfoil((900, 500), chord, [200.0, 250.0], min_section_cells=1)

    assert polygon_area(body.outline()) == pytest.approx(0.08221 * chord**2, rel=2e-6)
    assert abs(int(body.mask.sum()) - 0.08221 * chord**2) < staircase_bound(
        body.outline()
    )


def test_the_cleanup_removes_only_the_columns_that_the_section_is_thinner_than() -> (
    None
):
    """A column is removed where the section is under two cells thick: the nose and the edge."""
    chord, edge = 300.0, 200.0
    kept = airfoil((900, 500), chord, [edge, 250.0], min_section_cells=1).mask
    cleaned = airfoil((900, 500), chord, [edge, 250.0], min_section_cells=2).mask
    removed = torch.nonzero(kept & ~cleaned)[:, 0].double()
    x = ((removed - edge) / chord).clamp(0.0, 1.0)
    thickness = 2 * chord * FourDigitThickness(0.12).half_thickness(x)

    assert removed.numel() > 0
    assert bool((cleaned.sum(dim=0)[cleaned.any(dim=0)] >= 2).all())
    assert float(thickness.max()) < 2.0 + 1.0


def test_a_row_left_with_one_solid_cell_by_the_column_step_is_cleared() -> None:
    """
    The rows are cleared after the columns, so a column that goes can leave a row of one
    cell.

    A 0006 section of chord 41 pitched 20 degrees has such a row at its tip.
    """
    args = ((90, 70), 41, [10.0, 30.3])
    raw = airfoil(*args, "0006", angle_of_attack_deg=20.0, min_section_cells=1).mask
    cleaned = airfoil(*args, "0006", angle_of_attack_deg=20.0, min_section_cells=2).mask
    columns_only = raw.clone()
    columns_only[columns_only.sum(dim=1) < 2, :] = False

    assert not bool((raw.sum(dim=0) == 1).any())
    assert bool((columns_only.sum(dim=0) == 1).any())
    assert not bool((cleaned.sum(dim=0) == 1).any())
    assert int(columns_only.sum()) - int(cleaned.sum()) == 1


def test_the_mask_of_a_symmetric_section_at_zero_pitch_is_symmetric_about_the_chord_line() -> (
    None
):
    """A centre line on a cell centre makes the flip about that row an exact
    symmetry."""
    mask = airfoil((200, 101), 60, [40.0, 50.0]).mask

    assert torch.equal(mask, mask.flip(1))


def test_the_mask_stays_inside_the_chord_and_the_thickness_of_the_section() -> None:
    chord = 100.0
    mask = airfoil((300, 200), chord, [50.0, 100.0]).mask
    solid_x, solid_y = torch.nonzero(mask, as_tuple=True)

    assert float(solid_x.min()) >= 50.0 - 1
    assert float(solid_x.max()) <= 150.0
    assert float((solid_y - 100.0).abs().max()) <= 0.06 * chord + 1


# ---------------------------------------------------------------- pitch


def test_a_positive_angle_of_attack_lifts_the_leading_edge() -> None:
    """Nose up for a flow along +x: the nose is at a larger y than the tail."""
    mask = airfoil((300, 200), 100, [100.0, 100.0], angle_of_attack_deg=10.0).mask
    x, y = torch.nonzero(mask, as_tuple=True)
    nose = y[x <= x.min() + 5].float().mean()
    tail = y[x >= x.max() - 5].float().mean()

    assert float(nose) > float(tail) + 8


def test_a_turn_about_the_quarter_chord_keeps_that_point_in_place() -> None:
    chord = 100.0
    flat = airfoil((300, 200), chord, [100.0, 100.0])
    pitched = airfoil((300, 200), chord, [100.0, 100.0], angle_of_attack_deg=20.0)

    np.testing.assert_allclose(
        flat.outline()[0] + [0.25 * chord, 0.0], [125.0, 100.0], atol=1e-12
    )
    shift = pitched.outline() - flat.outline()
    nearest = np.argmin(np.linalg.norm(flat.outline() - [125.0, 100.0], axis=1))
    assert np.linalg.norm(shift[nearest]) < 0.5 * np.linalg.norm(shift[0])
    assert np.linalg.norm(shift[0]) == pytest.approx(
        2 * 0.25 * chord * math.sin(math.radians(10.0)), rel=1e-2
    )


def test_the_pitch_rotates_the_outline_rigidly() -> None:
    flat = airfoil((300, 200), 100, [100.0, 100.0]).outline()
    pitched = airfoil((300, 200), 100, [100.0, 100.0], angle_of_attack_deg=17.0)

    a, b = flat, pitched.outline()

    for i, j in ((0, 600), (100, 900), (300, 1100)):
        assert np.linalg.norm(a[i] - a[j]) == pytest.approx(
            np.linalg.norm(b[i] - b[j]), rel=1e-12
        )


def test_the_area_does_not_depend_on_the_pitch() -> None:
    for angle in (0.0, 8.0, 25.0):
        body = airfoil(
            (900, 700),
            300,
            [300.0, 350.0],
            angle_of_attack_deg=angle,
            min_section_cells=1,
        )

        assert polygon_area(body.outline()) == pytest.approx(0.08221 * 300**2, rel=2e-6)
        assert abs(int(body.mask.sum()) - 0.08221 * 300**2) < staircase_bound(
            body.outline()
        )


# ---------------------------------------------------------------- 3-D and cleanup


def test_a_3d_grid_extrudes_the_section_along_the_whole_third_axis() -> None:
    flat = airfoil((120, 80), 40, [30.0, 40.0]).mask
    solid = airfoil((120, 80, 6), 40, [30.0, 40.0, 3.0]).mask

    assert solid.shape == (120, 80, 6)
    assert torch.equal(solid, flat[:, :, None].expand(-1, -1, 6))


@pytest.mark.parametrize(
    ("span", "layers"),
    [(5.0, [3, 4, 5, 6, 7]), (4.0, [3, 4, 5, 6, 7]), (3.0, [4, 5, 6]), (0.5, [5])],
)
def test_a_finite_span_is_centred_on_the_third_leading_edge_coordinate(
    span, layers
) -> None:
    """A layer is solid when its centre is within half the span of the coordinate."""
    solid = airfoil((120, 80, 11), 40, [30.0, 40.0, 5.0], span=span).mask

    assert torch.nonzero(solid.any(dim=(0, 1))).flatten().tolist() == layers


def test_a_sliver_one_cell_thick_is_cleared() -> None:
    thin = airfoil((200, 100), 60, [50.0, 50.0], min_section_cells=1).mask
    cleaned = airfoil((200, 100), 60, [50.0, 50.0], min_section_cells=2).mask

    assert int(thin.sum()) > int(cleaned.sum())
    assert int(thin.sum(dim=1).masked_select(thin.sum(dim=1) > 0).min()) == 1
    assert int(cleaned.sum(dim=1).masked_select(cleaned.sum(dim=1) > 0).min()) >= 2
    assert int(cleaned.sum(dim=0).masked_select(cleaned.sum(dim=0) > 0).min()) >= 2


def test_closing_the_trailing_edge_removes_the_area_that_the_coefficient_a4_carries() -> (
    None
):
    """
    The area difference is ``2 (5 t) (a4_open - a4_closed) / 5`` times the square of the chord.

    The closed form has ``a4 = -0.1036``, the open form ``-0.1015``, so a 0030 section of
    chord 400 loses 0.00126 C^2 = 201.6 cells.
    """
    grid, chord, edge = (700, 300), 400, [100.0, 150.0]
    open_edge = airfoil(grid, chord, edge, "0030", min_section_cells=1)
    closed = airfoil(
        grid, chord, edge, "0030", closed_trailing_edge=True, min_section_cells=1
    )
    lost = int(open_edge.mask.sum()) - int(closed.mask.sum())
    expected = 2 * 5 * 0.30 * (0.1036 - 0.1015) / 5 * chord**2

    assert expected == pytest.approx(201.6, rel=1e-3)
    assert not bool((closed.mask & ~open_edge.mask).any())
    assert abs(lost - expected) < staircase_bound(
        open_edge.outline()
    ) + staircase_bound(closed.outline())


def test_the_outline_has_twice_the_stations_less_the_shared_leading_edge() -> None:
    assert airfoil((200, 100), 60, [50.0, 50.0], points=300).outline().shape == (
        599,
        2,
    )


# ---------------------------------------------------------------- thickness


def test_a_thickness_scales_the_area_of_the_section_and_not_its_chord() -> None:
    chord = 300.0
    for ratio in (0.09, 0.12, 0.15):
        body = airfoil(
            (900, 500), chord, [200.0, 250.0], thickness=ratio, min_section_cells=1
        )

        assert polygon_area(body.outline()) == pytest.approx(
            0.08221 / 0.12 * ratio * chord**2, rel=2e-6
        )
        assert abs(
            int(body.mask.sum()) - 0.08221 / 0.12 * ratio * chord**2
        ) < staircase_bound(body.outline())


def test_the_thickness_of_the_digits_is_a_thickness_of_0_12_for_0012() -> None:
    plain = airfoil((200, 120), 60, [50.0, 60.0])
    stated = airfoil((200, 120), 60, [50.0, 60.0], thickness=0.12)

    assert torch.equal(plain.mask, stated.mask)
    np.testing.assert_array_equal(plain.outline(), stated.outline())


def test_a_thickness_set_later_rebuilds_the_mask_of_the_new_section() -> None:
    body = airfoil((200, 120), 60, [50.0, 60.0], "2412")

    body.apply_params({"thickness": 0.165})
    fresh = airfoil((200, 120), 60, [50.0, 60.0], "2412", thickness=0.165)

    assert torch.equal(body.mask, fresh.mask)
    assert int(body.mask.sum()) > int(
        airfoil((200, 120), 60, [50.0, 60.0], "2412").mask.sum()
    )


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"thickness": 0.0}, "thickness"),
        ({"thickness": 1.5}, "thickness"),
        ({"thickness.x": 0.1}, "is scalar"),
    ],
)
def test_a_thickness_the_section_cannot_take_is_refused(params, match) -> None:
    body = airfoil((200, 120), 60, [50.0, 60.0])

    with pytest.raises(ValueError, match=match):
        body.apply_params(params)


# ---------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"naca": 12}, "quote the designation"),
        ({"naca": "12"}, "4-digit or 5-digit"),
        ({"chord": 0.0}, "chord must be positive"),
        ({"chord": -4.0}, "chord must be positive"),
        ({"chord": math.inf}, "chord must be positive"),
        ({"span": 0.0}, "span must be positive"),
        ({"min_section_cells": 0}, "min_section_cells"),
        ({"leading_edge": [10.0]}, "one value for each axis"),
        ({"leading_edge": [10.0, 10.0, 10.0]}, "one value for each axis"),
        ({"leading_edge": [900.0, 10.0]}, "no solid cell"),
        ({"chord": 3.0}, "no solid cell"),
    ],
)
def test_an_airfoil_that_cannot_be_built_is_refused_with_its_reason(
    kwargs: dict[str, Any], match: str
) -> None:
    arguments: dict[str, Any] = {
        "naca": "0012",
        "chord": 60.0,
        "leading_edge": [50.0, 50.0],
        "spatial_grid": (200, 100),
        "numeric": CPU64,
        "boundary_spec": WALL,
    }
    arguments.update(kwargs)

    with pytest.raises((ValueError, TypeError), match=match):
        Airfoil(**arguments)


def test_a_1d_grid_is_refused() -> None:
    with pytest.raises(ValueError, match="2-D or 3-D grid"):
        airfoil((100,), 20, [10.0])


# ---------------------------------------------------------------- authored form


def test_a_case_authors_an_airfoil_in_length_units_with_a_cell_address() -> None:
    entry = {
        "kind": "Airfoil",
        "enforcement": "link_wall",
        "naca": "2412",
        "chord": 6.0,
        "leading_edge": [4.05, 5.05],
        "angle_of_attack_deg": 5.0,
    }

    obstacles = load_obstacles(
        [entry], spatial_grid=[200, 100], cell_size=0.1, numeric=CPU64
    )
    (wall,) = obstacles.link_walls
    direct = airfoil(
        (200, 100), 60.0, [40.0, 50.0], naca="2412", angle_of_attack_deg=5.0
    )

    assert isinstance(wall, Airfoil)
    assert wall.chord == pytest.approx(60.0)
    assert wall.leading_edge == pytest.approx((40.0, 50.0))
    assert wall.control_id == "Airfoil"
    assert torch.equal(wall.mask, direct.mask)


def test_a_parameter_set_rebuilds_the_mask_of_the_new_section() -> None:
    body = airfoil((300, 200), 60, [50.0, 100.0], min_section_cells=1)
    before = int(body.mask.sum())

    body.apply_params(
        {
            "chord": 90.0,
            "angle_of_attack_deg": 6.0,
            "leading_edge.y": 110.0,
            "pitch_pivot": 0.5,
        }
    )
    expected = airfoil(
        (300, 200),
        90,
        [50.0, 110.0],
        angle_of_attack_deg=6.0,
        pitch_pivot=0.5,
        min_section_cells=1,
    )

    assert int(body.mask.sum()) > 2 * before
    assert torch.equal(body.mask, expected.mask)


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"leading_edge": 10.0}, "requires a component"),
        ({"chord.x": 10.0}, "is scalar"),
        ({"chord": -1.0}, "chord must be positive"),
        ({"span": 0.0}, "span must be positive"),
        ({"radius": 3.0}, "does not support params.radius"),
    ],
)
def test_a_parameter_the_airfoil_cannot_take_is_refused(params, match) -> None:
    body = airfoil((300, 200), 60, [50.0, 100.0])

    with pytest.raises((ValueError, TypeError), match=match):
        body.apply_params(params)


def test_the_continuum_ibm_is_refused_for_an_airfoil() -> None:
    entry = {
        "kind": "Airfoil",
        "enforcement": "continuum_ibm",
        "naca": "0012",
        "chord": 60.0,
        "leading_edge": [50.0, 50.0],
    }

    with pytest.raises(NotImplementedError, match="Airfoil"):
        load_obstacles([entry], spatial_grid=[200, 100], cell_size=1.0, numeric=CPU64)
