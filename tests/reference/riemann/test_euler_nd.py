# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The exact solution of a Riemann problem that is oblique to the mesh and moving
(`neurde/reference/riemann/euler_nd.py`): it is the one-dimensional solution along the
normal, carried by the boost."""

from __future__ import annotations

import math

import pytest
import torch
from neurde.config.components.riemann import RiemannIC
from neurde.reference.riemann import exact_riemann
from neurde.reference.riemann.euler_nd import exact_riemann_field

GAMMA = 1.4
SOD = {
    "interface": 0.5,
    "left": {"density": 1.0, "pressure": 0.15},
    "right": {"density": 0.125, "pressure": 0.015},
}
LAX = {
    "interface": 0.5,
    "left": {"density": 0.445, "velocity": 0.698, "pressure": 3.528},
    "right": {"density": 0.5, "pressure": 0.571},
}
TIME = 0.2
COSINE, SINE = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))


def field(ic: RiemannIC, coordinates: list[torch.Tensor], t: float = TIME):
    return exact_riemann_field(
        ic,
        gamma=GAMMA,
        gas_constant=1.0,
        coordinates=coordinates,
        lo=[0.0] * len(coordinates),
        length=[1.0] * len(coordinates),
        t=t,
    )


def centres(cells: int) -> torch.Tensor:
    return (torch.arange(cells, dtype=torch.float64) + 0.5) / cells


@pytest.mark.parametrize("problem", [SOD, LAX], ids=("sod", "lax"))
def test_a_normal_along_the_first_axis_is_the_one_dimensional_solution(
    problem: dict[str, object],
) -> None:
    ic = RiemannIC.model_validate({**problem, "normal": (1.0, 0.0)})
    x, y = centres(40), centres(8)

    two_d = field(ic, [x, y])

    one_d = exact_riemann(**ic.problem(1.0, x0=0.5), gamma=GAMMA, x=x, t=TIME)
    assert one_d is not None
    for name in ("density", "pressure"):
        assert torch.equal(two_d[name], one_d[name][:, None].expand(40, 8))
    assert torch.equal(
        two_d["velocity"][..., 0], one_d["velocity"][:, None].expand(40, 8)
    )
    assert torch.count_nonzero(two_d["velocity"][..., 1]) == 0


def test_the_field_is_the_one_dimensional_solution_of_the_distance_along_the_normal() -> (
    None
):
    ic = RiemannIC.model_validate({**SOD, "normal": (COSINE, SINE)})
    x, y = centres(30), centres(30)

    two_d = field(ic, [x, y])

    xx, yy = torch.meshgrid(x, y, indexing="ij")
    distance = COSINE * (xx - 0.5) + SINE * (yy - 0.5)
    one_d = exact_riemann(
        **ic.problem(1.0, x0=0.0), gamma=GAMMA, x=distance.reshape(-1), t=TIME
    )
    assert one_d is not None
    assert torch.equal(two_d["density"].reshape(-1), one_d["density"])
    assert torch.equal(two_d["pressure"].reshape(-1), one_d["pressure"])
    speed = one_d["velocity"].reshape(30, 30)
    assert torch.equal(two_d["velocity"][..., 0], speed * COSINE)
    assert torch.equal(two_d["velocity"][..., 1], speed * SINE)


def test_the_normal_is_normalised_and_the_left_state_is_on_the_side_it_points_from() -> (
    None
):
    long = RiemannIC.model_validate({**SOD, "normal": (3.0 * COSINE, 3.0 * SINE)})
    unit = RiemannIC.model_validate({**SOD, "normal": (COSINE, SINE)})
    x, y = centres(16), centres(16)

    same = field(long, [x, y])["density"], field(unit, [x, y])["density"]

    assert torch.allclose(same[0], same[1], rtol=1e-14, atol=0.0)
    assert float(same[0][0, 0]) == 1.0 and float(same[0][-1, -1]) == 0.125


def test_the_solution_of_a_three_dimensional_problem_depends_on_the_body_diagonal_only() -> (
    None
):
    ic = RiemannIC.model_validate({**SOD, "normal": (1.0, 1.0, 1.0)})
    x = centres(12)

    cube = field(ic, [x, x, x])["density"]

    # The sum of the three indices is all a cell is told: the roles of the axes swap.
    assert torch.allclose(cube, cube.permute(1, 2, 0), rtol=1e-12, atol=0.0)
    assert torch.allclose(cube, cube.transpose(0, 2), rtol=1e-12, atol=0.0)
    assert float(cube[0, 0, 0]) == 1.0 and float(cube[-1, -1, -1]) == 0.125


@pytest.mark.parametrize("problem", [SOD, LAX], ids=("sod", "lax"))
def test_a_boost_carries_the_solution_and_adds_to_the_velocity(
    problem: dict[str, object],
) -> None:
    boost = (0.6, -0.4)
    moving = RiemannIC.model_validate(
        {**problem, "normal": (COSINE, SINE), "boost": boost}
    )
    at_rest = RiemannIC.model_validate({**problem, "normal": (COSINE, SINE)})
    x, y = centres(24), centres(24)

    carried = field(moving, [x, y])
    # Euler is Galilean invariant: the point the carried solution is at, at rest, is the
    # one the boost has moved it from.
    back = field(at_rest, [x - boost[0] * TIME, y - boost[1] * TIME])

    assert torch.allclose(carried["density"], back["density"], rtol=1e-13, atol=0.0)
    assert torch.allclose(carried["pressure"], back["pressure"], rtol=1e-13, atol=0.0)
    shifted = back["velocity"] + torch.tensor(boost, dtype=torch.float64)
    assert torch.allclose(carried["velocity"], shifted, rtol=1e-13, atol=1e-15)


def test_a_boost_along_the_front_leaves_the_solution_where_it_was_and_moves_the_gas() -> (
    None
):
    tangent = (-SINE, COSINE)
    moving = RiemannIC.model_validate(
        {**SOD, "normal": (COSINE, SINE), "boost": tuple(0.7 * c for c in tangent)}
    )
    at_rest = RiemannIC.model_validate({**SOD, "normal": (COSINE, SINE)})
    x, y = centres(20), centres(20)

    moved, still = field(moving, [x, y]), field(at_rest, [x, y])

    assert torch.allclose(moved["density"], still["density"], rtol=1e-14, atol=0.0)
    assert torch.allclose(
        moved["velocity"] - still["velocity"],
        torch.tensor([0.7 * t for t in tangent], dtype=torch.float64).expand(20, 20, 2),
        atol=1e-14,
    )


def test_a_normal_of_the_wrong_length_or_none_at_all_is_refused() -> None:
    with pytest.raises(ValueError, match="zero vector"):
        RiemannIC.model_validate({**SOD, "normal": (0.0, 0.0)})
    three = RiemannIC.model_validate({**SOD, "normal": (1.0, 1.0, 1.0)})
    with pytest.raises(ValueError, match="3 components in a 2-dimensional"):
        three.direction(2)
    with pytest.raises(ValueError, match="boost"):
        RiemannIC.model_validate({**SOD, "boost": (1.0,)}).boost_velocity(2)
    with pytest.raises(ValueError, match="has 1 component in a 2-dimensional"):
        RiemannIC.model_validate({**SOD, "boost": (1.0,)}).boost_velocity(2)
