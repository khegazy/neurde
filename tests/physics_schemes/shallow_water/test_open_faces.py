# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Shallow water with open faces: an inlet, a prescribed-depth outlet and wave-carrying ones.

The force and ``Phi`` read the state a face sets (a read past the grid repeats the face
cell, `neurde.utils.differences.displaced`), and the faces are the shared
`Inlet`, `PressureOutlet`, `ConvectiveOutflow` and `RiemannOutflow`, which act on the
physics' own mass, the depth. The exact solutions: a uniform flow through the channel stays
uniform, and steady subcritical flow over a bump is the Bernoulli solution, at second
order; a pulse leaves through the outflows with a fraction of it reflected, measured against
the same pulse in a domain five times as long.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.physics_schemes.common.capabilities import RiemannInvariants
from neurde.physics_schemes.shallow_water.physics import ShallowWater
from neurde.solver.base import BaseSolver
from neurde.utils.differences import displaced
from tests.support.lbm import lbm_solver
from tests.support.physics import lattice, lattice_stencil
from tests.support.solvers import (
    fresh_solver_for,
    rollout_from_observables,
)

GRAVITY = 0.2
"""``case.physics.parameters.gravity`` of `testing/minimal_swe` (lattice units)."""
VISCOSITY = (
    "~case.physics.parameters.reynolds",
    "+case.physics.parameters.kinematic_viscosity=0.05",
)
"""A viscosity stated, not a Reynolds number of the channel's length."""


def _channel(
    nx: int,
    ny: int,
    height: float,
    *,
    steps: int = 100,
    obstacles: str | None = None,
    periodic_y: bool = True,
    outlet: str = "pressure_outlet",
    speed: float = 0.0,
) -> BaseSolver:
    """An inlet on the low x face and an *outlet* of depth ``height`` on the high one (a
    ``riemann_outflow`` also takes the exterior's *speed*), with ``y`` periodic or
    closed by *obstacles*; the reference depth is *height*."""
    velocity = f", velocity: {speed}" if outlet == "riemann_outflow" else ""
    faces = (
        "x: {low: {type: inlet}, "
        f"high: {{type: {outlet}, mass: {height}{velocity}}}}}"
    )
    config = f"Periodic: {{axes: [y]}}, {faces}" if periodic_y else faces
    return fresh_solver_for(
        "testing/minimal_swe",
        f"case.discretization.spatial.grid=[{nx},{ny}]",
        f"case.discretization.temporal.grid={steps}",
        f"case.physics.parameters.reference.height={height}",
        *VISCOSITY,
        "~case.boundary_conditions",
        f"+case.boundary_conditions={{{config}}}",
        *(() if obstacles is None else (f"+case.obstacles=[{obstacles}]",)),
        "io.save_every_n=1",
    )


def _flow_through(
    solver: BaseSolver,
    height: torch.Tensor,
    speed: float,
    bed: torch.Tensor | None = None,
    steps: int = 100,
) -> dict[str, torch.Tensor]:
    velocity = torch.zeros(1, 2, *height.shape[2:], dtype=torch.float64)
    velocity[:, 0] = speed
    observables = {
        "height": height,
        "velocity": velocity,
        "temperature": torch.ones_like(height),
    }
    if bed is not None:
        observables["bed_height"] = bed
    return rollout_from_observables(
        solver,
        observables,
        steps=steps,
        resume_simulation=True,
        equilibrium_start=True,
    )


def test_a_read_past_an_open_face_repeats_the_face_cell_and_a_periodic_axis_wraps() -> (
    None
):
    field = torch.arange(5, dtype=torch.float64).reshape(1, 1, 5, 1)

    def at(offset: int, *, wrap: bool) -> list[float]:
        return displaced(field, 2, offset, wrap=wrap).flatten().tolist()

    assert at(2, wrap=False) == [2.0, 3.0, 4.0, 4.0, 4.0]
    assert at(2, wrap=True) == [2.0, 3.0, 4.0, 0.0, 1.0]
    assert at(-1, wrap=False) == [0.0, 0.0, 1.0, 2.0, 3.0]
    assert at(-1, wrap=True) == [4.0, 0.0, 1.0, 2.0, 3.0]


def test_the_gradient_at_an_open_face_is_the_one_sided_half_of_the_slope() -> None:
    """
    A ramp in ``x`` has the centred slope in the interior; a face cell reads itself for
    the cell past it, which halves the difference.

    ``y`` still wraps.
    """
    stencil = lattice_stencil(lattice("D2Q9"), frozenset({1}))
    ramp = torch.arange(8, dtype=torch.float64).reshape(1, 1, 8, 1).expand(1, 1, 8, 4)

    slope = stencil.gradient(ramp.contiguous())[0, 0]

    torch.testing.assert_close(slope[1:-1], torch.ones(6, 4, dtype=torch.float64))
    torch.testing.assert_close(slope[0], torch.full((4,), 0.5, dtype=torch.float64))
    torch.testing.assert_close(slope[-1], torch.full((4,), 0.5, dtype=torch.float64))


@pytest.mark.parametrize("outlet", ["pressure_outlet", "riemann_outflow"])
@pytest.mark.parametrize("height", [1.0, 2.0])
def test_uniform_flow_through_an_inlet_and_an_outlet_stays_uniform(
    height: float, outlet: str
) -> None:
    """The inlet prescribes the reference depth and the freestream speed, the outlet its
    depth (or, for the Riemann outflow, the exterior's depth and speed): the uniform
    state of both is the exact solution (the depth 2 also shows that the faces read
    ``height`` where a density would have been)."""
    nx, ny, steps = 32, 6, 200
    speed = 0.1 * math.sqrt(GRAVITY * height)
    out = _flow_through(
        _channel(nx, ny, height, steps=steps, outlet=outlet, speed=speed),
        torch.full((1, 1, nx, ny), height, dtype=torch.float64),
        speed,
        steps=steps,
    )

    torch.testing.assert_close(
        out["height"][0, 0],
        torch.full((steps, nx, ny), height, dtype=torch.float64),
        rtol=0,
        atol=1e-12,
    )
    torch.testing.assert_close(
        out["velocity"][0, 0],
        torch.full((steps, nx, ny), speed, dtype=torch.float64),
        rtol=0,
        atol=1e-12,
    )


def test_uniform_flow_along_free_slip_walls_between_an_inlet_and_an_outlet() -> None:
    """Walls on the y rims of an open channel: a free-slip wall exerts no shear, so the
    uniform flow is still exact, at the corners where the walls meet the faces too."""
    nx, ny, steps = 24, 12, 100
    wall = "wall: {type: solid_wall, momentum: free_slip}"
    obstacles = ", ".join(
        f"{{kind: Box, enforcement: link_wall, low: [0, {row}], high: [{nx - 1}, {row}], {wall}}}"
        for row in (0, ny - 1)
    )
    solver = _channel(nx, ny, 1.0, steps=steps, obstacles=obstacles, periodic_y=False)
    speed = 0.1 * math.sqrt(GRAVITY)
    out = _flow_through(
        solver, torch.ones(1, 1, nx, ny, dtype=torch.float64), speed, steps=steps
    )

    manager = lbm_solver(solver).obstacles.walls
    assert manager is not None and manager.solid_mask is not None
    fluid = ~manager.solid_mask
    torch.testing.assert_close(
        out["height"][0, 0][:, fluid],
        torch.ones(steps, int(fluid.sum()), dtype=torch.float64),
        rtol=0,
        atol=1e-12,
    )
    torch.testing.assert_close(
        out["velocity"][0, 0][:, fluid],
        torch.full((steps, int(fluid.sum())), speed, dtype=torch.float64),
        rtol=0,
        atol=1e-12,
    )


def _bump_error(nx: int, steps: int, outlet: str) -> float:
    """The largest departure of the steady depth over a Gaussian bump from Bernoulli's
    ``h + z + q² / (2 g h²) = h0 + u0² / (2 g)`` (subcritical root, ``q = h0 u0``)."""
    ny, amplitude = 6, 0.05
    speed = 0.1 * math.sqrt(GRAVITY)
    cells = torch.arange(nx, dtype=torch.float64) + 0.5
    bed = amplitude * torch.exp(-(((cells - nx / 2) / (nx / 10)) ** 2))
    head = 1.0 + speed**2 / (2 * GRAVITY)
    depth = 1.0 - bed
    for _ in range(50):
        residual = depth**3 + (bed - head) * depth**2 + speed**2 / (2 * GRAVITY)
        depth = depth - residual / (3 * depth**2 + 2 * (bed - head) * depth)
    spread = (1, 1, nx, ny)
    out = _flow_through(
        _channel(nx, ny, 1.0, steps=steps, outlet=outlet, speed=speed),
        depth.reshape(1, 1, nx, 1).expand(spread).contiguous(),
        speed,
        bed=bed.reshape(1, 1, nx, 1).expand(spread).contiguous(),
        steps=steps,
    )
    return float((out["height"][0, 0, -1, :, 0] - depth).abs().max())


@pytest.mark.slow
@pytest.mark.parametrize("outlet", ["pressure_outlet", "riemann_outflow"])
def test_steady_flow_over_a_bump_is_bernoullis_solution_at_second_order(
    outlet: str,
) -> None:
    """The bed's force and the open faces together: the steady depth converges to the
    exact one at second order (doubling the resolution cuts the error by about four)."""
    coarse = _bump_error(32, 2500, outlet)
    fine = _bump_error(64, 5000, outlet)

    assert coarse / fine > 3.0
    assert fine < 1.3e-3


def test_the_stencil_keeps_its_open_axes_through_a_rollout() -> None:
    """
    The grid is refreshed at every rollout; the stencil `require_domain` told which axes
    wrap is not rebuilt there (it was, and an open axis wrapped back to its far face:

    a uniform state cannot see that, both ends hold it).
    """
    solver = _channel(16, 4, 1.0, steps=2)
    _flow_through(solver, torch.ones(1, 1, 16, 4, dtype=torch.float64), 0.04, steps=2)

    physics = lbm_solver(solver).physics
    assert isinstance(physics, ShallowWater)
    assert physics.stencil.periodic_axes == frozenset({1})


def _release(
    faces: str,
    length: int,
    centre: float,
    *,
    steps: int,
    amplitude: float,
    split: str,
    froude: float,
    periodic_x: bool = False,
) -> torch.Tensor:
    """The depth over time of a Gaussian pulse of depth *amplitude* and width 4 cells at
    *centre*, in a channel of *length* cells (``nu = 0.01``) with *faces* on ``x`` (or
    periodic in ``x``), a uniform flow of *froude* times the celerity and the pressure
    split *split*."""
    ny = 6
    config = (
        "Periodic: {axes: [x, y]}"
        if periodic_x
        else f"Periodic: {{axes: [y]}}, {faces}"
    )
    solver = fresh_solver_for(
        "testing/minimal_swe",
        f"case.discretization.spatial.grid=[{length},{ny}]",
        f"case.discretization.temporal.grid={steps}",
        "~case.physics.parameters.reynolds",
        "+case.physics.parameters.kinematic_viscosity=0.01",
        f"+case.physics.parameters.pressure_split={split}",
        f"case.physics.parameters.Fr={froude or 0.1}",
        "~case.boundary_conditions",
        f"+case.boundary_conditions={{{config}}}",
        "io.save_every_n=1",
    )
    cells = torch.arange(length, dtype=torch.float64)
    pulse = amplitude * torch.exp(-((cells - centre) ** 2) / (2 * 4.0**2))
    depth = (1.0 + pulse).reshape(1, 1, length, 1).expand(1, 1, length, ny)
    velocity = torch.zeros(1, 2, length, ny, dtype=torch.float64)
    velocity[:, 0] = froude * math.sqrt(GRAVITY)
    out = rollout_from_observables(
        solver,
        {
            "height": depth.contiguous(),
            "velocity": velocity,
            "temperature": torch.ones(1, 1, length, ny, dtype=torch.float64),
        },
        steps=steps,
        resume_simulation=True,
        equilibrium_start=True,
    )
    return out["height"][0, 0]


def _convective(side_speed: float) -> str:
    return f"type: convective_outflow, speed: fixed, speed_value: {side_speed}"


def _reflected_fraction(
    box: torch.Tensor, reference: torch.Tensor, at: int, amplitude: float
) -> tuple[float, float, float]:
    """The reflected fraction of a half-pulse at step *at*, once the reflections are
    clear of the faces and one another, and the largest departure from the rest depth
    then and at the end."""
    departure = (box - 1.0).abs().amax(dim=(1, 2))
    fraction = float((box[at] - reference[at]).abs().max()) / (amplitude / 2)
    return fraction, float(departure[at]), float(departure[-1])


@pytest.mark.parametrize(
    ("split", "amplitude"),
    [("lattice", 0.02), ("hydrostatic", 0.02), ("lattice", 0.1)],
)
def test_a_pulse_leaves_through_convective_faces_with_a_tenth_of_it_reflected(
    split: str, amplitude: float
) -> None:
    """At the wave speed the face carries a pulse out: about 9 % of each half-pulse comes
    back with the lattice split and about 2 % with the hydrostatic one, where only the
    five-point correction reads past the face (with the face cell repeated there it was
    9 % too; a zero-gradient face sends back 34 % and a
    prescribed depth 84 %), at 2 % or 10 % of the depth alike, against the same pulse in
    a periodic domain five times as long. The depth stays bounded, where wrapped reads
    across the faces grew a tilt of it between them to order one."""
    steps, nx = 300, 96
    face = _convective(math.sqrt(GRAVITY))
    box = _release(
        f"x: {{low: {{{face}}}, high: {{{face}}}}}",
        nx,
        nx / 2,
        steps=steps,
        amplitude=amplitude,
        split=split,
        froude=0.0,
    )
    long = _release(
        "",
        5 * nx,
        5 * nx / 2,
        steps=steps,
        amplitude=amplitude,
        split=split,
        froude=0.0,
        periodic_x=True,
    )[:, 2 * nx : 3 * nx]

    reflected, at_separation, at_end = _reflected_fraction(box, long, 180, amplitude)

    assert reflected < (0.03 if split == "hydrostatic" else 0.11)
    assert at_end <= at_separation


def test_a_pulse_leaves_a_flow_through_a_convective_face_as_it_does_at_rest() -> None:
    """With a flow of a third of the celerity through the channel (an inlet on the low
    face, the outflow on the high one at the speed ``c + u`` of what leaves), a pulse
    set off towards the outflow comes back about a tenth, against the same flow in a
    channel three times as long."""
    steps, nx, froude = 300, 96, 0.3
    celerity = math.sqrt(GRAVITY)
    faces = (
        "x: {low: {type: inlet}, high: {"
        f"{_convective(celerity * (1.0 + froude))}}}}}"
    )
    box = _release(
        faces,
        nx,
        0.75 * nx,
        steps=steps,
        amplitude=0.02,
        split="lattice",
        froude=froude,
    )
    long = _release(
        faces,
        3 * nx,
        0.75 * nx,
        steps=steps,
        amplitude=0.02,
        split="lattice",
        froude=froude,
    )[:, :nx]

    reflected, _, at_end = _reflected_fraction(box, long, 120, 0.02)

    assert reflected < 0.15
    assert at_end < 0.5 * 0.02


def _riemann(speed: float) -> str:
    return f"type: riemann_outflow, velocity: {speed}"


@pytest.mark.parametrize(
    ("split", "amplitude"),
    [("lattice", 0.02), ("hydrostatic", 0.02), ("lattice", 0.1), ("lattice", -0.1)],
)
def test_a_pulse_leaves_through_riemann_faces_with_a_twentieth_of_it_reflected(
    split: str, amplitude: float
) -> None:
    """The face carries the outgoing invariant ``u_n + 2 sqrt(g h)`` out at its own speed
    and holds the incoming one: 2 to 3 % of each half-pulse comes back with the lattice split and about 1 % with the
    hydrostatic one (the convective face at the wave speed, tuned to it, 9 % and 2 %), a surge or a trough alike, with either
    pressure split, against the same pulse in a periodic domain five times as long."""
    steps, nx = 300, 96
    face = _riemann(0.0)
    box = _release(
        f"x: {{low: {{{face}}}, high: {{{face}}}}}",
        nx,
        nx / 2,
        steps=steps,
        amplitude=amplitude,
        split=split,
        froude=0.0,
    )
    long = _release(
        "",
        5 * nx,
        5 * nx / 2,
        steps=steps,
        amplitude=amplitude,
        split=split,
        froude=0.0,
        periodic_x=True,
    )[:, 2 * nx : 3 * nx]

    reflected, at_separation, at_end = _reflected_fraction(box, long, 180, amplitude)

    assert abs(reflected) < (0.02 if split == "hydrostatic" else 0.04)
    assert at_end <= at_separation


def test_a_pulse_leaves_a_flow_through_a_riemann_face_with_a_twentieth_reflected() -> (
    None
):
    """With a flow of a third of the celerity through the channel (an inlet on the low
    face, the Riemann outflow on the high one told the through-flow), a pulse set off
    towards the outflow comes back about 3 %, against the same flow in a channel three
    times as long; no wave speed is stated (the convective face needs ``c + u``)."""
    steps, nx, froude = 300, 96, 0.3
    faces = (
        "x: {low: {type: inlet}, high: {"
        f"{_riemann(froude * math.sqrt(GRAVITY))}}}}}"
    )
    box = _release(
        faces,
        nx,
        0.75 * nx,
        steps=steps,
        amplitude=0.02,
        split="lattice",
        froude=froude,
    )
    long = _release(
        faces,
        3 * nx,
        0.75 * nx,
        steps=steps,
        amplitude=0.02,
        split="lattice",
        froude=froude,
    )[:, :nx]

    reflected, _, at_end = _reflected_fraction(box, long, 120, 0.02)

    assert reflected < 0.045
    assert at_end < 0.5 * 0.02


def test_the_riemann_invariant_is_the_integral_of_the_wave_speed_over_the_depth() -> (
    None
):
    """``dPhi/dh = c / h`` (the definition), ``2 sqrt(g h)`` for shallow water, and the
    depth recovered from it; an invariant at or below zero is a dry bed."""
    physics = lbm_solver(_channel(8, 4, 1.0, steps=1)).physics
    assert isinstance(physics, RiemannInvariants)
    depth = torch.tensor([0.5, 1.0, 2.0, 3.0], dtype=torch.float64)
    step = 1e-6

    slope = (
        physics.get_riemann_invariant(depth + step)
        - physics.get_riemann_invariant(depth - step)
    ) / (2 * step)

    torch.testing.assert_close(slope, physics.get_wave_speed(depth) / depth)
    torch.testing.assert_close(
        physics.get_riemann_invariant(depth), 2 * torch.sqrt(GRAVITY * depth)
    )
    torch.testing.assert_close(
        physics.get_mass_from_riemann_invariant(physics.get_riemann_invariant(depth)),
        depth,
    )
    assert float(physics.get_mass_from_riemann_invariant(torch.tensor(-1.0))) < 1e-12
