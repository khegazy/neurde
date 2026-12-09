# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/subgrid`: the eddy-viscosity closures, the flow sensors and the shock
viscosity of the lattice step and of the finite-volume step, in the solver's units.

What the lattice states with a cell of 1 and a step of 1 these take with the cell *spacings*
and the step, so a field that is the same in physical terms is read the same: a velocity of
``a x`` has the dilatation ``a`` whatever the cell, and a viscosity is a length squared over a
time. The scalings written here are the dimensional ones, each from the formula of its model.
"""

from __future__ import annotations

import pytest
import torch
from neurde.subgrid.eddy import (
    GRADIENT_OPERATORS,
    dynamic_constant,
    eddy_viscosity,
    filter_width,
    velocity_gradient,
)
from neurde.subgrid.sensors import (
    derivative_sum,
    dilatation,
    enstrophy,
)
from neurde.subgrid.shock import (
    ducros_viscosity,
    pressure_sensor_viscosity,
)
from tests.support.contexts import CPU64

N = 8
DTYPE = torch.float64
OPEN = (False, False)
"""A box with open faces on both axes: nothing wraps."""


def indices() -> tuple[torch.Tensor, torch.Tensor]:
    axis = torch.arange(N, dtype=DTYPE)
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    return x, y


def smooth_velocity(seed: int) -> torch.Tensor:
    """``(1, 2, N, N)`` periodic velocity with no symmetry of its own."""
    x, y = indices()
    k = 2.0 * torch.pi / N
    generator = torch.Generator().manual_seed(seed)
    phase = 6.0 * torch.rand(4, generator=generator, dtype=DTYPE)
    return torch.stack(
        [
            torch.sin(k * x + phase[0]) * torch.cos(2 * k * y + phase[1]),
            torch.cos(k * x + phase[2]) * torch.sin(k * y + phase[3]),
        ]
    )[None]


@pytest.mark.parametrize("width", (0.5, 3.0))
def test_a_velocity_of_a_x_has_the_dilatation_a_in_any_cell(width: float) -> None:
    """``u_x = a x`` with ``x = width i``: ``a``, however wide the cells."""
    x, _ = indices()
    velocity = torch.stack([2.0 * width * x, torch.zeros_like(x)])[None]

    theta = dilatation(velocity, (width, width), OPEN)

    assert theta[0, 0, 2:-2, 2:-2].allclose(
        torch.full_like(theta[0, 0, 2:-2, 2:-2], 2.0)
    )


@pytest.mark.parametrize("width", (0.5, 3.0))
def test_a_rigid_rotation_has_its_vorticity_in_any_cell(width: float) -> None:
    """``u = w (-y, x)``: ``omega = 2 w``, ``omega^2 = 4 w^2``."""
    x, y = indices()
    velocity = torch.stack([-0.1 * width * y, 0.1 * width * x])[None]

    squared = enstrophy(velocity, (width, width), OPEN)

    assert float(squared[0, 0, 2:-2, 2:-2].mean()) == pytest.approx(0.04, rel=1e-12)


@pytest.mark.parametrize("width", (0.5, 3.0))
def test_the_second_derivative_of_x_squared_is_two_in_any_cell(width: float) -> None:
    x, _ = indices()
    field = ((width * x) ** 2)[None, None]

    second = derivative_sum(field, 2, (width, width), OPEN)

    assert float(second[0, 0, 3, 3]) == pytest.approx(2.0, rel=1e-12)


def test_the_filter_width_is_the_side_of_the_cube_of_the_cells_volume() -> None:
    assert filter_width((1.0, 1.0, 1.0)) == 1.0
    assert filter_width((2.0, 2.0)) == pytest.approx(2.0)
    assert filter_width((1.0, 4.0)) == pytest.approx(2.0)
    assert filter_width((1.0, 2.0, 4.0)) == pytest.approx(2.0)


@pytest.mark.parametrize("name", sorted(GRADIENT_OPERATORS))
@pytest.mark.parametrize("width", (0.5, 3.0))
def test_an_eddy_viscosity_goes_with_the_width_of_the_cell_for_the_same_field(
    name: str, width: float
) -> None:
    """``D`` is of degree one in the gradient, which goes as ``1 / dx``, and the filter
    is ``dx``: ``nu_t (dx) = C^2 dx^2 D(g / dx) = dx nu_t (1)`` for one field of
    values."""
    velocity = smooth_velocity(3)
    if name == "sigma":
        velocity = torch.cat([velocity, 0.7 * velocity[:, :1] * velocity[:, 1:]], dim=1)
        velocity = velocity[..., None].expand(-1, -1, -1, -1, N).contiguous()
        spacings: tuple[float, ...] = (width,) * 3
        unit: tuple[float, ...] = (1.0,) * 3
    else:
        spacings, unit = (width,) * 2, (1.0,) * 2

    wide = eddy_viscosity(name, 0.04, velocity, spacings, CPU64)
    cells = eddy_viscosity(name, 0.04, velocity, unit, CPU64)

    assert float(cells.abs().max()) > 0.0
    # where D is exactly zero, sigma's smallest singular value leaves sqrt(eps) |g| of roundoff
    atol = 1e-8 if name == "sigma" else 1e-14
    torch.testing.assert_close(wide, width * cells, rtol=1e-10, atol=atol)


@pytest.mark.parametrize("width", (0.5, 3.0))
def test_the_dynamic_constant_is_a_length_squared_and_the_gradient_goes_as_one_over_it(
    width: float,
) -> None:
    """``C dx^2 = L : M / (M : M)`` is ``u^2 / g^2``: it goes as ``dx^2``, and ``|grad
    u|`` as ``1 / dx`` for one field of values, so the viscosity ``2 C dx^2 |grad u|``
    as ``dx``."""
    velocity = smooth_velocity(5)

    constant, norm = dynamic_constant(velocity, (width, width))
    unit_constant, unit_norm = dynamic_constant(velocity, (1.0, 1.0))

    assert float(unit_constant.max()) > 0.0
    torch.testing.assert_close(
        constant, width**2 * unit_constant, rtol=1e-10, atol=1e-14
    )
    torch.testing.assert_close(norm, unit_norm / width, rtol=1e-12, atol=0.0)


def test_the_gradient_is_the_central_difference_over_the_spacings() -> None:
    x, _ = indices()
    wave = torch.sin(2.0 * torch.pi * x / N)[None, None]
    velocity = torch.cat([wave, torch.zeros_like(wave)], dim=1)

    gradient = velocity_gradient(velocity, (0.5, 2.0))
    unit = velocity_gradient(velocity, (1.0, 1.0))

    assert float(unit[:, 0, 0].abs().max()) > 0.0
    torch.testing.assert_close(gradient[:, 0, 0], unit[:, 0, 0] / 0.5)
    torch.testing.assert_close(gradient[:, 0, 1], unit[:, 0, 1] / 2.0)


@pytest.mark.parametrize(("width", "step"), [(0.5, 0.25), (3.0, 2.0)])
def test_the_pressure_sensor_adds_a_diffusion_number_per_step(
    width: float, step: float
) -> None:
    """``s_c`` is a viscosity per step in cells squared: ``mu* = rho s_c dx^2 / dt``
    times the sensor, so ``(mu* / rho) dt / dx^2`` is the lattice's value, whatever the
    cell and the step."""
    generator = torch.Generator().manual_seed(9)
    density = 1.0 + torch.rand(1, 1, N, N, generator=generator, dtype=DTYPE)
    pressure = 1.0 + 0.2 * torch.rand(1, 1, N, N, generator=generator, dtype=DTYPE)
    spacings = (width, width)

    mu = pressure_sensor_viscosity(
        coefficient=0.3,
        density=density,
        pressure=pressure,
        spacings=spacings,
        periodic=OPEN,
        dt=step,
    )
    lattice = pressure_sensor_viscosity(
        coefficient=0.3,
        density=density,
        pressure=pressure,
        spacings=(1.0, 1.0),
        periodic=OPEN,
        dt=1.0,
    )

    assert float(lattice.max()) > 0.0
    torch.testing.assert_close(
        mu / density * step / width**2, lattice / density, rtol=1e-12, atol=0.0
    )


@pytest.mark.parametrize("order", (1, 2))
@pytest.mark.parametrize("width", (0.5, 3.0))
def test_the_ducros_viscosity_goes_with_the_cell_for_the_same_field(
    order: int, width: float
) -> None:
    """``dilatation`` goes as ``1 / dx``, its ``r``-th derivative as ``1 / dx^(r + 1)``,
    the switch is a ratio, and the coefficient takes ``dx^(r + 2)``: ``mu* (dx) = dx mu*
    (1)``."""
    velocity = smooth_velocity(7)
    density = torch.ones(1, 1, N, N, dtype=DTYPE)
    kwargs = {
        "coefficient": 1.0,
        "vorticity_weight": 100.0,
        "order": order,
        "density": density,
        "velocity": velocity,
        "periodic": OPEN,
        "eps": 0.0,
    }

    wide = ducros_viscosity(spacings=(width, width), **kwargs)
    cells = ducros_viscosity(spacings=(1.0, 1.0), **kwargs)

    assert float(cells.max()) > 0.0
    torch.testing.assert_close(wide, width * cells, rtol=1e-10, atol=1e-14)
