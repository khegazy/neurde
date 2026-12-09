# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Shu's isentropic vortex (`neurde/reference/vortex.py`): a steady solution of the Euler
equations in the frame of the flow, which the flow carries."""

from __future__ import annotations

import math

import pytest
import torch
from neurde.config.components.vortex import IsentropicVortexIC
from neurde.reference.vortex import isentropic_vortex

BOX = 10.0


def vortex(**changes: object) -> IsentropicVortexIC:
    block = {
        "density": 1.0,
        "pressure": 1.0,
        "strength": 5.0,
        "radius": 1.0,
        "center": (0.5, 0.5),
        "boost": (1.0, 1.0),
    }
    return IsentropicVortexIC.model_validate({**block, **changes})


def mesh_value(
    ic: IsentropicVortexIC, gamma: float, x: torch.Tensor, y: torch.Tensor, t: float
):
    """The fields at the points ``(x_i, y_i)`` (the diagonal of the mesh the function
    builds, so each point carries its own gradient)."""
    state = isentropic_vortex(
        ic, gamma=gamma, coordinates=[x, y], lo=[0.0, 0.0], length=[BOX, BOX], t=t
    )
    index = torch.arange(x.numel())
    return (
        state["density"][index, index],
        state["velocity"][index, index],
        state["pressure"][index, index],
    )


@pytest.mark.parametrize(
    ("gamma", "strength", "density", "pressure", "radius"),
    [(1.4, 5.0, 1.0, 1.0, 1.0), (5.0 / 3.0, 8.0, 0.7, 2.3, 1.7)],
    ids=("shu", "other-gas-and-scale"),
)
def test_the_vortex_at_rest_is_a_steady_isentropic_solution_of_the_euler_equations(
    gamma: float, strength: float, density: float, pressure: float, radius: float
) -> None:
    """Mass, momentum and entropy balance to roundoff in the frame of the flow, for any
    strength, scale and base state: the scaling by ``sqrt(p / rho)`` and the core."""
    ic = vortex(
        density=density,
        pressure=pressure,
        strength=strength,
        radius=radius,
        boost=(0.0, 0.0),
    )
    points = torch.rand(
        40, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(3)
    )
    x = (3.0 + 4.0 * points[:, 0]).requires_grad_(True)
    y = (3.0 + 4.0 * points[:, 1]).requires_grad_(True)

    rho, velocity, p = mesh_value(ic, gamma, x, y, 0.0)
    u, v = velocity[:, 0], velocity[:, 1]

    def gradient(f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dx, dy = torch.autograd.grad(f.sum(), (x, y), create_graph=True)
        return dx, dy

    mass = gradient(rho * u)[0] + gradient(rho * v)[1]
    ux, uy = gradient(u)
    vx, vy = gradient(v)
    px, py = gradient(p)
    entropy_x, entropy_y = gradient(p * rho ** (-gamma))
    scale = float(px.abs().max())
    assert scale > 0.05
    assert float(mass.abs().max()) < 1e-13 * scale
    assert float((rho * (u * ux + v * uy) + px).abs().max()) < 1e-13 * scale
    assert float((rho * (u * vx + v * vy) + py).abs().max()) < 1e-13 * scale
    assert float((u * entropy_x + v * entropy_y).abs().max()) < 1e-13


def test_the_flow_carries_the_vortex_and_brings_it_back_after_a_period() -> None:
    ic = vortex(boost=(3.0, 2.0))
    axis = (torch.arange(32, dtype=torch.float64) + 0.5) * BOX / 32

    def at(t: float):
        return isentropic_vortex(
            ic,
            gamma=1.4,
            coordinates=[axis, axis],
            lo=[0.0, 0.0],
            length=[BOX, BOX],
            t=t,
        )

    start, later, period = at(0.0), at(0.5), at(BOX / 1.0)

    # Ten time units carry (3, 2) round the box three and two times.
    for name in ("density", "pressure", "velocity"):
        assert torch.allclose(period[name], start[name], rtol=0.0, atol=1e-13)
    # Half a unit carries it (1.5, 1.0): the field at a cell is the one 1.5 and 1.0 behind.
    behind = isentropic_vortex(
        ic,
        gamma=1.4,
        coordinates=[axis - 1.5, axis - 1.0],
        lo=[0.0, 0.0],
        length=[BOX, BOX],
        t=0.0,
    )
    assert torch.allclose(later["density"], behind["density"], rtol=0.0, atol=1e-13)
    assert torch.allclose(later["velocity"], behind["velocity"], rtol=0.0, atol=1e-13)


def test_the_core_is_where_the_formula_says_and_the_far_field_is_the_flow() -> None:
    ic = vortex()
    gamma, beta = 1.4, 5.0
    axis = torch.tensor([5.0, 0.05], dtype=torch.float64)

    state = isentropic_vortex(
        ic,
        gamma=gamma,
        coordinates=[axis, axis],
        lo=[0.0, 0.0],
        length=[BOX, BOX],
        t=0.0,
    )

    theta = 1.0 - (gamma - 1.0) * beta**2 * math.e / (8.0 * gamma * math.pi**2)
    assert float(state["density"][0, 0]) == pytest.approx(
        theta ** (1.0 / (gamma - 1.0)), rel=1e-14
    )
    assert float(state["pressure"][0, 0]) == pytest.approx(
        theta ** (gamma / (gamma - 1.0)), rel=1e-14
    )
    # At the centre the swirl is zero, so the velocity is the flow's; so is the corner's.
    assert state["velocity"][0, 0].tolist() == [1.0, 1.0]
    assert float(state["density"][1, 1]) == pytest.approx(1.0, abs=1e-9)


def test_a_vortex_in_three_dimensions_is_uniform_along_the_axis_and_flows_along_it() -> (
    None
):
    ic = vortex(boost=(1.0, 1.0, 0.5))
    axis = (torch.arange(8, dtype=torch.float64) + 0.5) * BOX / 8

    state = isentropic_vortex(
        ic,
        gamma=1.4,
        coordinates=[axis, axis, axis[:3]],
        lo=[0.0] * 3,
        length=[BOX, BOX, 5.0],
        t=0.0,
    )

    assert state["velocity"].shape == (8, 8, 3, 3)
    assert torch.equal(
        state["velocity"][..., 2], torch.full((8, 8, 3), 0.5, dtype=torch.float64)
    )
    assert torch.equal(state["density"][..., 0], state["density"][..., 2])


def test_a_vortex_states_its_flow_and_turns_in_a_plane() -> None:
    with pytest.raises(ValueError, match="density and pressure"):
        IsentropicVortexIC.model_validate({"boost": (1.0, 1.0)})
    with pytest.raises(ValueError, match="plane"):
        vortex(boost=(1.0,))


def test_the_vortex_turns_counter_clockwise() -> None:
    """Shu's sign: to the right of the centre the swirl is up, above it to the left."""
    ic = vortex(boost=(0.0, 0.0))
    right = torch.tensor([6.0], dtype=torch.float64)
    above = torch.tensor([6.0], dtype=torch.float64)
    centre = torch.tensor([5.0], dtype=torch.float64)

    east = isentropic_vortex(
        ic,
        gamma=1.4,
        coordinates=[right, centre],
        lo=[0.0, 0.0],
        length=[BOX, BOX],
        t=0.0,
    )["velocity"][0, 0]
    north = isentropic_vortex(
        ic,
        gamma=1.4,
        coordinates=[centre, above],
        lo=[0.0, 0.0],
        length=[BOX, BOX],
        t=0.0,
    )["velocity"][0, 0]

    assert east[0] == 0.0 and east[1] > 0.5
    assert north[1] == 0.0 and north[0] < -0.5
