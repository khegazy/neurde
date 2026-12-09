# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The flow sensors (`neurde.subgrid.sensors`): zero where the flow is smooth, firing at
the discontinuity or the compression they are for."""

from __future__ import annotations

import pytest
import torch
from neurde.subgrid.sensors import (
    derivative_sum,
    dilatation,
    enstrophy,
    neighbourhood_median,
    pressure_curvature,
)
from neurde.utils.differences import neighbours
from tests.support.sensor_fields import DTYPE, OPEN, PERIODIC, UNIT, N, field, step_in_x


def test_a_neighbour_at_the_edge_is_the_cell_itself() -> None:
    values = field(torch.arange(N * N).reshape(N, N))
    below, above = neighbours(values, 0, wrap=False)
    assert torch.equal(below[..., 1:, :], values[..., :-1, :])
    assert torch.equal(below[..., 0, :], values[..., 0, :])
    assert torch.equal(above[..., :-1, :], values[..., 1:, :])
    assert torch.equal(above[..., -1, :], values[..., -1, :])
    below, above = neighbours(values, 1, wrap=False)
    assert torch.equal(below[..., 1:], values[..., :-1])
    assert torch.equal(above[..., -1], values[..., -1])


def test_a_neighbour_reads_along_its_own_axis_in_three_dimensions() -> None:
    values = torch.arange(4 * 5 * 6, dtype=DTYPE).reshape(1, 1, 4, 5, 6)
    below, above = neighbours(values, 2, wrap=False)
    assert torch.equal(below[..., 1:], values[..., :-1])
    assert torch.equal(above[..., :-1], values[..., 1:])


def test_the_pressure_sensor_is_zero_in_uniform_pressure_and_fires_at_a_jump() -> None:
    uniform = pressure_curvature(field(torch.full((N, N), 2.0)), OPEN)
    assert torch.equal(uniform, torch.zeros_like(uniform))

    jump = pressure_curvature(step_in_x(1.0, 3.0), OPEN)
    firing = jump[0, 0, :, 0] > 0
    assert firing.nonzero().flatten().tolist() == [N // 2 - 1, N // 2]


def test_the_pressure_sensor_value_at_a_jump_is_the_papers() -> None:
    """``|(p- - 2p + p+) / (p- + 2p + p+)| / 3`` on the cell below a 1 -> 3 jump, one axis
    contributing: ``(1 - 2 + 3) / (1 + 2 + 3) / 3``."""
    jump = pressure_curvature(step_in_x(1.0, 3.0), OPEN)
    assert jump[0, 0, N // 2 - 1, 0].item() == pytest.approx(2.0 / 6.0 / 3.0)


def test_the_dilatation_of_a_uniform_compression_is_its_slope() -> None:
    x = torch.arange(N, dtype=DTYPE)[:, None].expand(N, N)
    velocity = torch.stack([-0.1 * x, torch.zeros_like(x)])[None]
    theta = dilatation(velocity, UNIT, OPEN)
    assert theta[0, 0, 1:-1, :].mean().item() == pytest.approx(-0.1)


def test_a_rigid_rotation_has_vorticity_and_no_dilatation() -> None:
    y, x = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")
    x, y = x.to(DTYPE), y.to(DTYPE)
    velocity = torch.stack([-0.05 * x, 0.05 * y])[None]
    assert dilatation(velocity, UNIT, OPEN)[0, 0, 1:-1, 1:-1].abs().max().item() < 1e-12
    assert enstrophy(velocity, UNIT, OPEN)[
        0, 0, 1:-1, 1:-1
    ].mean().item() == pytest.approx(0.01)


def test_the_derivative_sum_is_the_slope_or_the_curvature() -> None:
    x = torch.arange(N, dtype=DTYPE)[:, None].expand(N, N)
    values = field(x**2)
    assert derivative_sum(values, 1, UNIT, OPEN)[0, 0, 3, 3].item() == pytest.approx(
        6.0
    )
    assert derivative_sum(values, 2, UNIT, OPEN)[0, 0, 3, 3].item() == pytest.approx(
        2.0
    )


def test_the_median_of_a_lone_spike_is_its_neighbours() -> None:
    values = torch.ones(1, 1, N, N, dtype=DTYPE)
    values[0, 0, 4, 4] = 50.0
    median = neighbourhood_median(values, OPEN)
    assert median[0, 0, 4, 4].item() == 1.0
    assert median.max().item() == 1.0


def test_a_neighbour_past_a_periodic_face_is_the_cell_on_the_other_side() -> None:
    values = field(torch.arange(N * N).reshape(N, N))
    below, above = neighbours(values, 0, wrap=True)
    assert torch.equal(below[..., 0, :], values[..., -1, :])
    assert torch.equal(above[..., -1, :], values[..., 0, :])


def test_the_first_derivative_of_a_slope_is_exact_in_every_cell_of_an_open_axis() -> (
    None
):
    """The edge cells take the one-sided difference, not half of it."""
    x = torch.arange(N, dtype=DTYPE)[:, None].expand(N, N)
    velocity = torch.stack([0.3 * x, torch.zeros_like(x)])[None]
    assert torch.allclose(
        dilatation(velocity, UNIT, OPEN), torch.full((1, 1, N, N), 0.3, dtype=DTYPE)
    )


def sensor_fields() -> tuple[torch.Tensor, torch.Tensor]:
    """A pressure pulse and a velocity of two modes, not symmetric about any plane."""
    generator = torch.Generator().manual_seed(2)
    pressure = 1.0 + torch.rand(1, 1, N, N, dtype=DTYPE, generator=generator)
    velocity = torch.rand(1, 2, N, N, dtype=DTYPE, generator=generator) - 0.5
    return pressure, velocity


SENSORS = {
    "pressure_curvature": lambda pressure, velocity: pressure_curvature(
        pressure, PERIODIC
    ),
    "dilatation": lambda pressure, velocity: dilatation(velocity, UNIT, PERIODIC),
    "enstrophy": lambda pressure, velocity: enstrophy(velocity, UNIT, PERIODIC),
    "derivative_sum": lambda pressure, velocity: derivative_sum(
        pressure, 2, UNIT, PERIODIC
    ),
    "neighbourhood_median": lambda pressure, velocity: neighbourhood_median(
        pressure, PERIODIC
    ),
}
"""Each sensor, on the fields of a box that wraps on both axes."""


@pytest.mark.parametrize("name", sorted(SENSORS))
@pytest.mark.parametrize("shift", ((3, 0), (0, 5), (3, 6)))
def test_a_sensor_on_a_periodic_box_commutes_with_a_translation_of_the_box(
    name: str, shift: tuple[int, int]
) -> None:
    """A periodic seam is an interior face: the sensor of a field moved across it is the
    moved sensor of the field (a cell does not read its own value where the box wraps)."""
    sensor = SENSORS[name]
    pressure, velocity = sensor_fields()

    def moved(values: torch.Tensor) -> torch.Tensor:
        return torch.roll(values, shift, dims=(2, 3))

    assert torch.allclose(
        sensor(moved(pressure), moved(velocity)), moved(sensor(pressure, velocity))
    )
