# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Ghost states of the finite-volume boundaries
(`neurde/solver/finite_volume/boundaries/ghost_states.py`).

Face states are ``(1, C, n)`` strips: scalars ``(1, 1, n)`` and velocity ``(1, D, n)``.
The channel axis is not the last one, which is the failure class these pin: a
``u[..., k]`` written into a spatial axis instead of a velocity component.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.config.common.boundary_conditions import (
    FaceSide,
    FaceSpec,
    FixedStateFace,
    FixedStripFace,
    GhostSpec,
    MovingMachShockFace,
    OutflowFace,
    PeriodicFace,
    ReflectiveFace,
    SplitFace,
)
from neurde.solver.finite_volume.boundaries.ghost_states import (
    GhostContext,
    ghost_state,
)
from tests.support.finite_volume import finite_volume_kinetics
from tests.support.finite_volume_solver import adjacent_face_observables

DT = torch.float64
KINETICS = finite_volume_kinetics()

OUTFLOW = OutflowFace(type="outflow")
REFLECTIVE = ReflectiveFace(type="reflective")
MOVING_MACH_SHOCK = MovingMachShockFace(
    type="moving_mach_shock",
    preshock=(1.4, 0.0, 0.0, 1.0),
    postshock=(8.0, 4.125 * math.sqrt(3.0), -4.125, 116.5),
    shock_angle_deg=60.0,
    front0=1.0 / 6.0 + 1.0 / math.tan(math.radians(60.0)),
    shock_normal_speed=10.0,
    transition_cells=0.0,
)
SPLIT_RULE = SplitFace(
    type="split", threshold=0.5, below_or_equal=OUTFLOW, above=REFLECTIVE
)


def face_strip(n: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """A face strip of *n* cells: density 1, a ramped velocity, T = 0.75, and its
    coordinate."""
    coord = torch.linspace(0.0, 1.0, n, dtype=DT)
    return {
        "density": torch.ones(1, 1, n, dtype=DT),
        "velocity": torch.stack(
            (
                torch.linspace(0.1, 0.5, n, dtype=DT),
                torch.linspace(-0.2, 0.3, n, dtype=DT),
            ),
            dim=0,
        ).unsqueeze(0),
        "temperature": torch.full((1, 1, n), 0.75, dtype=DT),
    }, coord


# --------------------------------------------------------------------------- #
# The ghost cell next to a domain face
# --------------------------------------------------------------------------- #

COLUMN = {
    "density": torch.tensor([[[1.2, 2.0, 3.0]]], dtype=DT),
    "velocity": torch.tensor([[[0.3, 0.5, 0.7], [0.1, -0.2, 0.4]]], dtype=DT),
    "temperature": torch.tensor([[[0.8, 1.1, 1.4]]], dtype=DT),
}


@pytest.mark.parametrize(
    ("side", "bc", "density", "velocity", "temperature"),
    [
        ("low", OUTFLOW, 1.2, (0.3, 0.1), 0.8),
        ("high", OUTFLOW, 3.0, (0.7, 0.4), 1.4),
        ("low", REFLECTIVE, 1.2, (-0.3, 0.1), 0.8),
        ("high", REFLECTIVE, 3.0, (-0.7, 0.4), 1.4),
    ],
    ids=("outflow-low", "outflow-high", "reflective-low", "reflective-high"),
)
def test_an_outflow_ghost_copies_the_adjacent_cell_and_a_reflective_one_flips_the_normal_velocity(
    side: FaceSide,
    bc: GhostSpec,
    density: float,
    velocity: tuple[float, float],
    temperature: float,
) -> None:
    adjacent = adjacent_face_observables(COLUMN, FaceSpec(axis=0, side=side))

    rho, u, T = ghost_state(
        observables=adjacent, bc=bc, ctx=GhostContext(kinetics=KINETICS, axis=0)
    )

    assert rho.shape == (1, 1, 1)
    assert u.shape == (1, 2, 1)
    torch.testing.assert_close(rho, torch.tensor([[[density]]], dtype=DT))
    torch.testing.assert_close(
        u, torch.tensor([[[velocity[0]], [velocity[1]]]], dtype=DT)
    )
    torch.testing.assert_close(T, torch.tensor([[[temperature]]], dtype=DT))


def test_a_fixed_state_ghost_takes_the_state_with_temperature_from_pressure() -> None:
    adjacent = adjacent_face_observables(COLUMN, FaceSpec(axis=0, side="low"))

    # (rho, ux, uy, p): T = p / rho
    rho, u, T = ghost_state(
        observables=adjacent,
        bc=FixedStateFace(type="fixed_state", state=(9.0, 1.5, -0.5, 22.5)),
        ctx=GhostContext(kinetics=KINETICS, axis=0),
    )

    torch.testing.assert_close(rho, torch.tensor([[[9.0]]], dtype=DT))
    torch.testing.assert_close(u, torch.tensor([[[1.5], [-0.5]]], dtype=DT))
    torch.testing.assert_close(T, torch.tensor([[[2.5]]], dtype=DT))


@pytest.mark.parametrize("n", [3, 4])
def test_a_fixed_state_ghost_fills_the_whole_face_strip(n: int) -> None:
    observables, coord = face_strip(n)

    rho, u, T = ghost_state(
        observables=observables,
        bc=FixedStateFace(type="fixed_state", state=(8.0, 1.0, -2.0, 16.0)),
        ctx=GhostContext(
            kinetics=KINETICS, axis=0, tangents=(coord,), time=0.0, dt=0.01, spacing=0.1
        ),
    )

    assert rho.shape == (1, 1, n)
    assert u.shape == (1, 2, n)
    assert torch.all(rho == 8.0)
    assert torch.all(u[:, 0] == 1.0)
    assert torch.all(u[:, 1] == -2.0)
    assert torch.all(T == 2.0)


@pytest.mark.parametrize("n", [3, 4])
def test_a_reflective_ghost_flips_the_whole_normal_velocity_channel(n: int) -> None:
    """A last-dimension bug would only touch spatial index 1 of the strip."""
    observables, coord = face_strip(n)

    rho, u, T = ghost_state(
        observables=observables,
        bc=REFLECTIVE,
        ctx=GhostContext(
            kinetics=KINETICS, axis=1, tangents=(coord,), time=0.0, dt=0.01, spacing=0.1
        ),
    )

    torch.testing.assert_close(rho, observables["density"])
    torch.testing.assert_close(T, observables["temperature"])
    torch.testing.assert_close(u[:, 0], observables["velocity"][:, 0])
    torch.testing.assert_close(u[:, 1], -observables["velocity"][:, 1])
    assert torch.count_nonzero(u[0, 1] + observables["velocity"][0, 1]) == 0


def test_a_split_boundary_dispatches_each_tangent_coordinate_to_its_own_rule() -> None:
    observables, coord = face_strip(5)
    rule = SplitFace(
        type="split",
        threshold=0.5,
        below_or_equal=FixedStateFace(type="fixed_state", state=(2.0, 0.0, 0.0, 2.0)),
        above=OUTFLOW,
    )

    rho, _, _ = ghost_state(
        observables=observables,
        bc=rule,
        ctx=GhostContext(kinetics=KINETICS, axis=0, tangents=(coord,), spacing=0.1),
    )

    below = coord <= 0.5
    assert torch.all(rho[0, 0, below] == 2.0)
    torch.testing.assert_close(rho[0, 0, ~below], observables["density"][0, 0, ~below])


def test_a_split_boundary_can_reflect_above_the_threshold() -> None:
    observables, coord = face_strip(5)
    rule = SPLIT_RULE

    _, u, _ = ghost_state(
        observables=observables,
        bc=rule,
        ctx=GhostContext(kinetics=KINETICS, axis=1, tangents=(coord,), spacing=0.1),
    )

    below = coord <= 0.5
    torch.testing.assert_close(u[0, 1, below], observables["velocity"][0, 1, below])
    torch.testing.assert_close(u[0, 1, ~below], -observables["velocity"][0, 1, ~below])


def test_a_fixed_strip_applies_inside_its_coordinate_window_and_falls_back_outside() -> (
    None
):
    observables, coord = face_strip(5)
    strip = FixedStripFace(
        type="fixed_strip",
        coord_min=0.25,
        coord_max=0.75,
        state=(4.0, 0.5, -1.0, 8.0),
        fallback=OUTFLOW,
    )

    rho, u, T = ghost_state(
        observables=observables,
        bc=strip,
        ctx=GhostContext(kinetics=KINETICS, axis=0, tangents=(coord,), spacing=0.1),
    )

    inside = (coord >= 0.25) & (coord <= 0.75)
    assert torch.all(rho[0, 0, inside] == 4.0)
    assert torch.all(u[0, 0, inside] == 0.5)
    assert torch.all(u[0, 1, inside] == -1.0)
    assert torch.all(T[0, 0, inside] == 2.0)
    torch.testing.assert_close(
        rho[0, 0, ~inside], observables["density"][0, 0, ~inside]
    )


def test_a_moving_mach_shock_ghost_depends_on_the_context_time() -> None:
    observables, coord = face_strip(3)
    states = {
        time: ghost_state(
            observables=observables,
            bc=MOVING_MACH_SHOCK,
            ctx=GhostContext(
                kinetics=KINETICS,
                axis=1,
                tangents=(coord,),
                time=time,
                dt=0.1,
                spacing=0.01,
            ),
        )
        for time in (0.0, 1.0)
    }

    rho, u, T = states[0.0]
    assert rho.shape == (1, 1, 3)
    assert u.shape == (1, 2, 3)
    assert T.shape == (1, 1, 3)
    assert torch.isfinite(u).all()
    assert not torch.equal(states[0.0][2], states[1.0][2])


def test_a_periodic_face_has_no_ghost_state() -> None:
    observables, _ = face_strip(3)
    with pytest.raises(ValueError, match="periodic"):
        ghost_state(
            observables=observables,
            bc=PeriodicFace(type="periodic"),
            ctx=GhostContext(kinetics=KINETICS, axis=0),
        )


def test_a_fixed_state_ghost_closes_the_temperature_with_the_gas_constant() -> None:
    """``T = p / (R rho)``: the same stated state is a colder gas where ``R`` is
    larger."""
    adjacent = adjacent_face_observables(COLUMN, FaceSpec(axis=0, side="low"))
    state = (2.0, 0.0, 0.0, 6.0)
    ghosts = {}
    for gas_constant in (1.0, 2.0):
        kinetics = finite_volume_kinetics(
            parameters={
                "prandtl": 0.71,
                "specific_heat_ratio": 1.4,
                "dynamic_viscosity": 0.1,
                "R_specific": gas_constant,
            }
        )
        _, _, T = ghost_state(
            observables=adjacent,
            bc=FixedStateFace(type="fixed_state", state=state),
            ctx=GhostContext(kinetics=kinetics, axis=0),
        )
        ghosts[gas_constant] = T

    torch.testing.assert_close(ghosts[1.0], torch.full_like(ghosts[1.0], 3.0))
    torch.testing.assert_close(ghosts[2.0], torch.full_like(ghosts[2.0], 1.5))
