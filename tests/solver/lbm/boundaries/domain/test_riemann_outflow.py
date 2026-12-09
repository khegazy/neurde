# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The Riemann-invariant outflow (`...boundaries.domain.riemann_outflow`): the face it
writes on a shallow-water solver, step by step, and what it asks of a physics."""

from __future__ import annotations

import math

import pytest
import torch
from neurde.config.common.boundary_conditions import RiemannOutflowFace
from neurde.fields import Fields
from neurde.solver.base import BaseSolver
from neurde.solver.lbm.forcing.population_source import held_back_populations
from pydantic import ValidationError
from tests.support.acoustic_standing_wave import uniform_medium
from tests.support.ibm import lattice_fields
from tests.support.lbm import domain_boundary, face_boundary_solver, lbm_solver
from tests.support.solvers import (
    fresh_solver_for,
    rollout_from_observables,
)

GRAVITY = 0.2
"""``case.physics.parameters.gravity`` of `testing/minimal_swe` (lattice units)."""
GRID = (8, 4)


def _invariant(depth: float) -> float:
    """``2 sqrt(g h)``, the Riemann invariant of shallow water."""
    return 2 * math.sqrt(GRAVITY * depth)


def _carrier(solver: BaseSolver, *, inner: int, depth: float, speed: float) -> Fields:
    """The carrier at rest at depth 1 but for the cell next to the face (index *inner*
    of x), which has *depth* and x velocity *speed*; it holds ``height``, as shallow
    water does."""
    fields = lattice_fields(
        GRID,
        velocity=[0.0, 0.0],
        dists={
            "F": torch.zeros(
                1, lbm_solver(solver).lattice.Q, *GRID, dtype=torch.float64
            )
        },
    )
    observables = fields.observables
    observables["height"] = observables.pop("density")
    observables["height"][:, :, inner, :] = depth
    observables["velocity"][:, 0, inner, :] = speed
    return fields


@pytest.mark.parametrize(
    ("side", "inner", "face", "sign"), [("high", -2, -1, 1.0), ("low", 1, 0, -1.0)]
)
def test_the_face_keeps_what_leaves_and_takes_the_exterior_for_what_would_enter(
    side: str, inner: int, face: int, sign: float
) -> None:
    """
    A fluid at depth 1 next to the face flowing out at 0.05, the exterior quiet at
    depth.

    2: the outgoing invariant ``u_n + 2 sqrt(g h)`` is the interior's, the incoming one
    ``u_n - 2 sqrt(g h)`` the exterior's, so ``u_n`` is half their sum and the depth
    follows from half their difference (on the low face the outward normal is ``-x``).
    """
    solver = face_boundary_solver(
        "riemann_outflow",
        grid=GRID,
        case="testing/minimal_swe",
        side=side,
        velocity=0.0,
        mass=2.0,
    )
    fields = _carrier(solver, inner=inner, depth=1.0, speed=sign * 0.05)
    solver = lbm_solver(solver)

    out = domain_boundary(solver)(solver, fields)

    outgoing = 0.05 + _invariant(1.0)
    incoming = 0.0 - _invariant(2.0)
    torch.testing.assert_close(
        out.observables["velocity"][:, 0, face, :],
        torch.full(
            (1, GRID[1]), sign * 0.5 * (outgoing + incoming), dtype=torch.float64
        ),
    )
    torch.testing.assert_close(
        out.observables["height"][:, :, face, :],
        torch.full(
            (1, 1, GRID[1]),
            (0.25 * (outgoing - incoming)) ** 2 / GRAVITY,
            dtype=torch.float64,
        ),
    )
    equilibrium = solver.equilibrium_at_observables(
        "F", out.observables, fields=out, context="test"
    )
    held_back = held_back_populations(solver, out, "F")
    assert held_back is not None and float(held_back[:, :, face, :].abs().max()) > 0.0
    torch.testing.assert_close(
        out.dists["F"][:, :, face, :], (equilibrium - held_back)[:, :, face, :]
    )


def test_an_unstated_exterior_depth_is_the_initial_conditions() -> None:
    """With no ``mass`` the exterior is the depth the initial condition states (1.5
    here, the reference being 1): a quiet interior at that depth is the exterior itself,
    so the face stays at rest at it."""
    solver = face_boundary_solver(
        "riemann_outflow",
        grid=GRID,
        case="testing/minimal_swe",
        velocity=0.0,
        overrides=("+case.initial_conditions.height=1.5",),
    )
    fields = _carrier(solver, inner=-2, depth=1.5, speed=0.0)

    out = domain_boundary(solver)(lbm_solver(solver), fields)

    torch.testing.assert_close(
        out.observables["height"][:, :, -1, :],
        torch.full((1, 1, GRID[1]), 1.5, dtype=torch.float64),
    )
    torch.testing.assert_close(
        out.observables["velocity"][:, 0, -1, :],
        torch.zeros(1, GRID[1], dtype=torch.float64),
        atol=1e-15,
        rtol=0,
    )


def test_a_velocity_along_the_face_is_carried_out_at_the_normal_speed() -> None:
    """
    The second step blends the remembered face and the new interior with the Courant.

    number of the face's own normal speed (0.05 after the first step, ``dt = dx = 1``):
    ``0.05 * 0.2 / 1.05`` of a cross flow of 0.2 reaches the face.
    """
    solver = face_boundary_solver(
        "riemann_outflow",
        grid=GRID,
        case="testing/minimal_swe",
        velocity=0.0,
        mass=1.0,
    )
    fields = _carrier(solver, inner=-2, depth=1.0, speed=0.1)
    solver = lbm_solver(solver)
    boundary = domain_boundary(solver)
    fields = boundary(solver, fields)

    fields.observables["velocity"][:, 1, -2, :] = 0.2
    out = boundary(solver, fields)

    torch.testing.assert_close(
        out.observables["velocity"][:, 1, -1, :],
        torch.full((1, GRID[1]), 0.05 * 0.2 / 1.05, dtype=torch.float64),
    )


def test_a_physics_without_riemann_invariants_cannot_have_this_face() -> None:
    """A gas states no isentropic wave speed here: the build refuses and says so."""
    with pytest.raises(NotImplementedError, match="no Riemann invariants"):
        face_boundary_solver("riemann_outflow", grid=GRID, velocity=0.0)


def test_the_face_config_states_the_exterior_and_has_no_default_for_its_velocity() -> (
    None
):
    face = RiemannOutflowFace.model_validate(
        {"type": "riemann_outflow", "velocity": 0.1, "mass": 2.0}
    )

    assert face.lbm_kwargs() == {"velocity": 0.1, "mass": 2.0}
    assert RiemannOutflowFace(type="riemann_outflow", velocity=0.0).lbm_kwargs() == {
        "velocity": 0.0
    }
    with pytest.raises(ValidationError, match="velocity"):
        RiemannOutflowFace.model_validate({"type": "riemann_outflow"})


SOUND_SPEED = math.sqrt(1.0 / 3.0)
"""The lattice sound speed of D2Q9 (``theta_0 = 1/3``)."""
VISCOSITY = 0.002
PHYSICS_CASES = {"wc": "testing/minimal_weakly", "acoustic": "testing/minimal"}


def _release_pulse(
    physics: str,
    *,
    faces: str,
    length: int,
    centre: float,
    steps: int,
    flow: float = 0.0,
    vortex: float = 0.0,
    periodic_x: bool = False,
) -> torch.Tensor:
    """
    The fields of a pulse of density 1e-3 (or, for *vortex* > 0, a Gaussian vortex of
    peak swirl speed *vortex*, core 4 cells, in a channel 32 cells across) at *centre*
    in a channel of *length* cells of the *physics* (``wc`` or ``acoustic``), a uniform
    flow of *flow* sound speeds along it, and *faces* on ``x`` (or periodic in ``x``).

    The viscosity is ``VISCOSITY`` at every length (the weakly compressible case states a
    Reynolds number of its length). Returns the density, and the velocity across the
    channel for a vortex.
    """
    ny = 32 if vortex else 8
    config = (
        "Periodic: {axes: [x, y]}"
        if periodic_x
        else f"Periodic: {{axes: [y]}}, {faces}"
    )
    mach = max(flow, 0.1)
    overrides = (
        (
            f"case.physics.parameters.reynolds={mach * SOUND_SPEED * length / VISCOSITY}",
            f"case.physics.parameters.mach={mach}",
        )
        if physics == "wc"
        else ("~case.physics.forcing_term",)
    )
    solver = fresh_solver_for(
        PHYSICS_CASES[physics],
        f"case.discretization.spatial.grid=[{length},{ny}]",
        f"case.discretization.temporal.grid={steps}",
        "~case.boundary_conditions",
        f"+case.boundary_conditions={{{config}}}",
        "io.save_every_n=1",
        *overrides,
    )
    x = torch.arange(length, dtype=torch.float64).reshape(length, 1)
    y = torch.arange(ny, dtype=torch.float64).reshape(1, ny)
    velocity = torch.zeros(1, 2, length, ny, dtype=torch.float64)
    velocity[:, 0] = flow * SOUND_SPEED
    if vortex:
        dx, dy = x - centre, y - ny / 2
        r2 = dx**2 + dy**2
        swirl = vortex * math.exp(0.5) * torch.exp(-r2 / 32.0) / 4.0
        velocity[:, 0] += (-dy * swirl).unsqueeze(0)
        velocity[:, 1] += (dx * swirl).unsqueeze(0)
        # Cyclostrophic balance of the isothermal gas, d ln rho / dr = u^2 / (c_s^2 r).
        density = torch.exp(
            -((vortex * math.exp(0.5)) ** 2) * torch.exp(-r2 / 16.0) * 3.0 / 4.0
        )
        density = density / density.mean()
    else:
        pulse = 1e-3 * torch.exp(-((x - centre) ** 2) / 72.0)
        density = (1.0 + pulse) * torch.ones(1, ny)
    out = rollout_from_observables(
        solver,
        {
            "density": density.reshape(1, 1, length, ny).contiguous(),
            "velocity": velocity,
            "temperature": torch.full(
                (1, 1, length, ny), 1.0 / 3.0, dtype=torch.float64
            ),
        },
        steps=steps,
        resume_simulation=True,
        equilibrium_start=True,
    )
    return out["velocity"][0, 1] if vortex else out["density"][0, 0] - 1.0


@pytest.mark.parametrize("physics", ["wc", "acoustic"])
def test_a_pulse_leaves_a_riemann_face_with_two_percent_reflected(physics: str) -> None:
    """A density pulse of width 6 cells leaves a box of 192 through two Riemann faces: 2 %
    of each half-pulse comes back, against the same pulse in a periodic domain five times
    as long (the convective face told the sound speed sends back 11.5 %, a zero-gradient
    face 26 %, a prescribed density 94 %). The faces need no sound speed: both physics
    are isothermal or linear, and state theirs."""
    steps, nx = 300, 192
    face = "type: riemann_outflow, velocity: 0.0, mass: 1.0"
    box = _release_pulse(
        physics,
        faces=f"x: {{low: {{{face}}}, high: {{{face}}}}}",
        length=nx,
        centre=nx / 2,
        steps=steps,
    )
    long = _release_pulse(
        physics,
        faces="",
        length=5 * nx,
        centre=5 * nx / 2,
        steps=steps,
        periodic_x=True,
    )[:, 2 * nx : 3 * nx]

    reflected = float((box[260] - long[260]).abs().max()) / 0.5e-3

    assert reflected < 0.04
    assert float(box[-1].abs().max()) < 0.04 * 0.5e-3


def test_a_pulse_leaves_a_flow_of_the_weakly_compressible_physics_with_a_few_percent() -> (
    None
):
    """With a flow of 0.3 sound speeds through the channel (an inlet on the low face,
    the Riemann face told the flow on the high one) a pulse set off towards the outflow
    comes back 3 %, against the same channel three times as long (the convective face at
    ``c_s + u``: 12 %, at the local speed: 24 %)."""
    steps, nx, flow = 300, 192, 0.3
    faces = (
        "x: {low: {type: inlet}, high: {"
        f"type: riemann_outflow, velocity: {flow * SOUND_SPEED}, mass: 1.0}}}}"
    )
    box = _release_pulse(
        "wc", faces=faces, length=nx, centre=0.75 * nx, steps=steps, flow=flow
    )
    long = _release_pulse(
        "wc", faces=faces, length=3 * nx, centre=0.75 * nx, steps=steps, flow=flow
    )[:, :nx]

    reflected = float((box[260] - long[260]).abs().max()) / 0.5e-3

    assert reflected < 0.05


@pytest.mark.slow
def test_a_vortex_leaves_a_weakly_compressible_riemann_face_without_a_trace() -> None:
    """
    A Gaussian vortex (peak swirl 0.018, 0.03 of a sound speed; core 4 cells) carried
    out at 0.3 sound speeds leaves the box and takes its swirl with it: what the box
    still holds of it across the channel is under 3 % of the peak against the same
    vortex in a channel three times as long.

    The fear was that a face built on sound waves would handle the vorticity worse (the
    sideways velocity is advected at the normal speed); it does as well as the
    convective face (0.8 %) and better than zero gradient (3 %).
    """
    nx, flow = 96, 0.3
    steps = int((nx - 0.3 * nx + 5 * 4 + 10) / (flow * SOUND_SPEED)) + 40
    faces = (
        "x: {low: {type: inlet}, high: {"
        f"type: riemann_outflow, velocity: {flow * SOUND_SPEED}, mass: 1.0}}}}"
    )
    box = _release_pulse(
        "wc",
        faces=faces,
        length=nx,
        centre=0.3 * nx,
        steps=steps,
        flow=flow,
        vortex=0.03,
    )
    long = _release_pulse(
        "wc",
        faces=faces,
        length=3 * nx,
        centre=0.3 * nx,
        steps=steps,
        flow=flow,
        vortex=0.03,
    )[:, :nx]

    left = float((box[-40] - long[-40]).abs().max()) / (0.03 * math.exp(-0.5))

    assert left < 0.03


def test_a_uniform_flow_through_an_inlet_and_a_riemann_face_stays_uniform() -> None:
    """The exterior state the face holds is the flow itself: a uniform flow of 0.3 sound
    speeds at density 2 (the reference density 2, so the faces read it, not a 1) is the
    exact solution."""
    nx, ny, steps, flow = 32, 6, 200, 0.3
    speed = flow * SOUND_SPEED
    solver = fresh_solver_for(
        "testing/minimal_weakly",
        f"case.discretization.spatial.grid=[{nx},{ny}]",
        f"case.discretization.temporal.grid={steps}",
        "case.physics.parameters.reference.density=2.0",
        f"case.physics.parameters.mach={flow}",
        "~case.boundary_conditions",
        "+case.boundary_conditions={Periodic: {axes: [y]}, x: {low: {type: inlet}, "
        f"high: {{type: riemann_outflow, velocity: {speed}, mass: 2.0}}}}}}",
        "io.save_every_n=1",
    )
    velocity = torch.zeros(1, 2, nx, ny, dtype=torch.float64)
    velocity[:, 0] = speed
    out = rollout_from_observables(
        solver,
        {
            "density": torch.full((1, 1, nx, ny), 2.0, dtype=torch.float64),
            "velocity": velocity,
            "temperature": torch.full((1, 1, nx, ny), 1.0 / 3.0, dtype=torch.float64),
        },
        steps=steps,
        resume_simulation=True,
        equilibrium_start=True,
    )

    torch.testing.assert_close(
        out["density"][0, 0],
        torch.full((steps, nx, ny), 2.0, dtype=torch.float64),
        rtol=0,
        atol=1e-10,
    )
    torch.testing.assert_close(
        out["velocity"][0, 0],
        torch.full((steps, nx, ny), speed, dtype=torch.float64),
        rtol=0,
        atol=1e-10,
    )


def test_an_acoustic_medium_cannot_have_a_riemann_face() -> None:
    """
    The invariant is built on one rest density and sound speed.

    A medium states them cell by cell, even one whose links are the lattice's (so the
    velocity-frame gate does not catch it): the build refuses and points at the sponge.
    """
    with pytest.raises(NotImplementedError, match="RiemannOutflow"):
        fresh_solver_for(
            "testing/minimal",
            uniform_medium(1.0),
            "~case.boundary_conditions",
            "+case.boundary_conditions={Periodic: {axes: [y]}, x: {low: {type: "
            "riemann_outflow, velocity: 0.0}, high: {type: neuman}}}",
        )
