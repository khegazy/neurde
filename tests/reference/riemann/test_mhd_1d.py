# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/reference/riemann/mhd_1d`: the exact Riemann solution of ideal MHD.

The oracle is written here and does not read the code under test. The conserved
variables and the flux of the one-dimensional equations give the Rankine-Hugoniot
conditions across every discontinuity of a solution. The primitive system gives the
condition that a fan must meet at every point. The published solution of the example of
[@Torrilhon2002] fixes the numbers. The symmetries of ideal MHD (a mirror, a Galilean
shift, a reversal of the field and a turn about the normal) must carry a solution to a
solution.
"""

from __future__ import annotations

import math
import random

import numpy as np
import pytest
import torch
from neurde.reference.riemann.mhd_1d import (
    MhdRiemannError,
    MhdRiemannSolution,
    MhdState,
    exact_mhd_riemann,
    solve_mhd_riemann,
)
from tests.support.mhd_riemann import wave_speeds

GAMMA = 5.0 / 3.0
DISCONTINUITIES = ("fast_shock", "slow_shock", "rotation")


def conserved_and_flux(
    state: MhdState, bx: float, gamma: float
) -> tuple[np.ndarray, np.ndarray]:
    """The conserved variables ``(rho, rho u, rho v, rho w, By, Bz, E)`` and their
    flux."""
    rho, p = state.density, state.pressure
    u, v, w = state.velocity
    by, bz = state.transverse_field
    b2 = bx * bx + by * by + bz * bz
    total = p + 0.5 * b2
    energy = p / (gamma - 1.0) + 0.5 * rho * (u * u + v * v + w * w) + 0.5 * b2
    vb = u * bx + v * by + w * bz
    q = np.array([rho, rho * u, rho * v, rho * w, by, bz, energy])
    f = np.array(
        [
            rho * u,
            rho * u * u + total - bx * bx,
            rho * u * v - bx * by,
            rho * u * w - bx * bz,
            by * u - bx * v,
            bz * u - bx * w,
            (energy + total) * u - bx * vb,
        ]
    )
    return q, f


def primitive_jacobian(q: np.ndarray, bx: float, gamma: float) -> np.ndarray:
    """The matrix ``A`` of ``q_t + A q_x = 0`` for ``q = (rho, u, v, w, By, Bz, p)``."""
    rho, u, v, w, by, bz, p = q
    a = np.zeros((7, 7))
    a[0, 0], a[0, 1] = u, rho
    a[1, 1], a[1, 4], a[1, 5], a[1, 6] = u, by / rho, bz / rho, 1.0 / rho
    a[2, 2], a[2, 4] = u, -bx / rho
    a[3, 3], a[3, 5] = u, -bx / rho
    a[4, 1], a[4, 2], a[4, 4] = by, -bx, u
    a[5, 1], a[5, 3], a[5, 5] = bz, -bx, u
    a[6, 1], a[6, 6] = gamma * p, u
    return a


def state_at(solution: MhdRiemannSolution, xi: float) -> MhdState:
    """The state of the solution on the ray *xi*."""
    fields = solution.sample(torch.tensor([xi], dtype=torch.float64))
    u, v, w = (float(c) for c in fields["velocity"][0])
    _, by, bz = (float(c) for c in fields["magnetic_field"][0])
    return MhdState(
        float(fields["density"][0]), (u, v, w), (by, bz), float(fields["pressure"][0])
    )


def primitives(state: MhdState, bx: float) -> np.ndarray:
    return np.array(
        [
            state.density,
            *state.velocity,
            *state.transverse_field,
            state.pressure,
        ]
    )


def random_problem(rng: random.Random) -> tuple[MhdState, MhdState, float]:
    bx = rng.uniform(0.3, 2.3)

    def state() -> MhdState:
        angle = rng.uniform(-math.pi, math.pi)
        size = rng.uniform(0.2, 2.0)
        return MhdState(
            rng.uniform(0.2, 5.0),
            (rng.uniform(-1, 1), rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)),
            (size * math.cos(angle), size * math.sin(angle)),
            rng.uniform(0.2, 5.0),
        )

    return state(), state(), bx


PROBLEMS = [random_problem(random.Random(seed)) for seed in range(12)]

TORRILHON_LEFT = MhdState(3.0, (0.0, 0.0, 0.0), (1.0, 0.0), 3.0)
TORRILHON_RIGHT = MhdState(1.0, (0.0, 0.0, 0.0), (math.cos(1.5), math.sin(1.5)), 1.0)
TORRILHON_BX = 1.5


def test_the_example_of_the_report_has_the_published_waves_and_states() -> None:
    """
    Table 1 and 2 of [@Torrilhon2002]: the speeds of the waves to six digits, and the
    state beside the contact.

    The report prints a transverse velocity 0.438321 where the solution has 0.438329.
    """
    solution = solve_mhd_riemann(TORRILHON_LEFT, TORRILHON_RIGHT, TORRILHON_BX, GAMMA)

    assert solution.kinds == (
        "fast_fan",
        "rotation",
        "slow_fan",
        "contact",
        "slow_shock",
        "rotation",
        "fast_shock",
    )
    published = [
        (-1.474922, -0.990247),
        (-0.631585, -0.631585),
        (-0.521395, -0.445268),
        (0.402052, 0.402052),
        (1.279598, 1.279598),
        (1.568067, 1.568067),
        (2.072332, 2.072332),
    ]
    for (_, slow, fast), (want_slow, want_fast) in zip(
        wave_speeds(solution), published, strict=True
    ):
        assert slow == pytest.approx(want_slow, abs=2e-6)
        assert fast == pytest.approx(want_fast, abs=2e-6)
    left, right = solution.contact_states()
    assert left.density == pytest.approx(2.200167, abs=2e-6)
    assert right.density == pytest.approx(1.408739, abs=2e-6)
    assert left.velocity == pytest.approx((0.402052, -0.286284, 0.438329), abs=2e-6)
    assert left.transverse_field == pytest.approx((0.413199, 0.651535), abs=2e-6)
    assert left.pressure == pytest.approx(1.789281, abs=2e-6)


@pytest.mark.parametrize("index", range(len(PROBLEMS)))
def test_every_discontinuity_obeys_the_rankine_hugoniot_conditions(index: int) -> None:
    left, right, bx = PROBLEMS[index]
    solution = solve_mhd_riemann(left, right, bx, GAMMA)

    checked = 0
    for kind, slow, fast in wave_speeds(solution):
        if kind not in DISCONTINUITIES:
            continue
        speed = slow
        before = state_at(solution, speed - 1e-7)
        after = state_at(solution, speed + 1e-7)
        qa, fa = conserved_and_flux(before, bx, GAMMA)
        qb, fb = conserved_and_flux(after, bx, GAMMA)
        scale = max(np.abs(fa).max(), np.abs(fb).max(), 1.0)
        jump = speed * (qb - qa) - (fb - fa)
        assert np.abs(jump).max() < 1e-7 * scale, kind
        checked += 1
    assert checked == sum(k in DISCONTINUITIES for k in solution.kinds) >= 2


def test_the_fields_inside_a_fan_obey_the_equations_of_the_fan() -> None:
    """``(A - xi I) dq/dxi = 0`` at three rays of every fan that is wider than 1e-3."""
    checked = 0
    for left, right, bx in PROBLEMS:
        solution = solve_mhd_riemann(left, right, bx, GAMMA)
        for kind, slow, fast in wave_speeds(solution):
            if kind not in ("fast_fan", "slow_fan") or fast - slow < 1e-3:
                continue
            for fraction in (0.2, 0.5, 0.8):
                xi = slow + fraction * (fast - slow)
                h = 1e-6 * (fast - slow)
                around = [
                    primitives(state_at(solution, xi + d), bx) for d in (-h, 0.0, h)
                ]
                slope = (around[2] - around[0]) / (2.0 * h)
                matrix = primitive_jacobian(around[1], bx, GAMMA)
                residual = np.linalg.norm((matrix - xi * np.eye(7)) @ slope)
                assert residual < 1e-5 * np.linalg.norm(slope), (kind, fraction)
                checked += 1
    assert checked >= 30


@pytest.mark.parametrize("index", range(len(PROBLEMS)))
def test_only_the_density_jumps_at_the_contact_and_the_waves_are_in_order(
    index: int,
) -> None:
    left, right, bx = PROBLEMS[index]
    solution = solve_mhd_riemann(left, right, bx, GAMMA)

    a, b = solution.contact_states()
    assert a.pressure == pytest.approx(b.pressure, rel=1e-10)
    assert a.velocity == pytest.approx(b.velocity, abs=1e-10)
    assert a.transverse_field == pytest.approx(b.transverse_field, abs=1e-10)
    speeds = [s for _, slow, fast in wave_speeds(solution) for s in (slow, fast)]
    assert speeds == sorted(speeds)


@pytest.mark.parametrize("index", range(len(PROBLEMS)))
def test_the_solution_reaches_both_states_far_from_the_waves(index: int) -> None:
    left, right, bx = PROBLEMS[index]
    solution = solve_mhd_riemann(left, right, bx, GAMMA)
    speeds = [s for _, slow, fast in wave_speeds(solution) for s in (slow, fast)]

    far_left = state_at(solution, speeds[0] - 1.0)
    far_right = state_at(solution, speeds[-1] + 1.0)

    for got, want in ((far_left, left), (far_right, right)):
        assert got.density == pytest.approx(want.density, rel=1e-12)
        assert got.pressure == pytest.approx(want.pressure, rel=1e-12)
        assert got.velocity == pytest.approx(want.velocity, abs=1e-12)
        assert got.transverse_field == pytest.approx(want.transverse_field, abs=1e-12)


def mirror(state: MhdState) -> MhdState:
    u, v, w = state.velocity
    by, bz = state.transverse_field
    return MhdState(state.density, (-u, v, w), (-by, -bz), state.pressure)


@pytest.mark.parametrize("index", range(4))
def test_the_mirror_of_a_problem_has_the_mirror_of_its_solution(index: int) -> None:
    """
    ``x -> -x`` swaps the sides and flips ``u``.

    Flipping the field too keeps ``Bx``.
    """
    left, right, bx = PROBLEMS[index]
    solution = solve_mhd_riemann(left, right, bx, GAMMA)
    mirrored = solve_mhd_riemann(mirror(right), mirror(left), bx, GAMMA)

    for xi in (-1.3, -0.4, 0.0, 0.2, 0.9):
        a, b = state_at(solution, xi), state_at(mirrored, -xi)
        assert mirror(a).density == pytest.approx(b.density, rel=1e-8)
        assert mirror(a).pressure == pytest.approx(b.pressure, rel=1e-8)
        assert mirror(a).velocity == pytest.approx(b.velocity, abs=1e-8)
        assert mirror(a).transverse_field == pytest.approx(b.transverse_field, abs=1e-8)


def test_a_galilean_shift_moves_the_solution_with_it() -> None:
    left, right, bx = PROBLEMS[0]
    shift = 0.7

    def moved(state: MhdState) -> MhdState:
        u, v, w = state.velocity
        return MhdState(
            state.density,
            (u + shift, v, w),
            state.transverse_field,
            state.pressure,
        )

    solution = solve_mhd_riemann(left, right, bx, GAMMA)
    shifted = solve_mhd_riemann(moved(left), moved(right), bx, GAMMA)

    for xi in (-1.3, -0.4, 0.2, 0.9):
        a, b = state_at(solution, xi), state_at(shifted, xi + shift)
        assert moved(a).velocity == pytest.approx(b.velocity, abs=1e-8)
        assert a.density == pytest.approx(b.density, rel=1e-8)


def test_reversing_the_whole_field_reverses_the_field_of_the_solution() -> None:
    left, right, bx = PROBLEMS[1]

    def reversed_field(state: MhdState) -> MhdState:
        by, bz = state.transverse_field
        return MhdState(state.density, state.velocity, (-by, -bz), state.pressure)

    solution = solve_mhd_riemann(left, right, bx, GAMMA)
    reverse = solve_mhd_riemann(reversed_field(left), reversed_field(right), -bx, GAMMA)

    for xi in (-1.3, -0.4, 0.2, 0.9):
        a, b = state_at(solution, xi), state_at(reverse, xi)
        assert reversed_field(a).transverse_field == pytest.approx(
            b.transverse_field, abs=1e-8
        )
        assert a.velocity == pytest.approx(b.velocity, abs=1e-8)
        assert a.pressure == pytest.approx(b.pressure, rel=1e-8)


def test_turning_the_problem_about_the_normal_turns_the_solution() -> None:
    left, right, bx = PROBLEMS[2]
    angle = 0.8
    c, s = math.cos(angle), math.sin(angle)

    def turned(state: MhdState) -> MhdState:
        u, v, w = state.velocity
        by, bz = state.transverse_field
        return MhdState(
            state.density,
            (u, c * v - s * w, s * v + c * w),
            (c * by - s * bz, s * by + c * bz),
            state.pressure,
        )

    solution = solve_mhd_riemann(left, right, bx, GAMMA)
    rotated = solve_mhd_riemann(turned(left), turned(right), bx, GAMMA)

    for xi in (-1.3, -0.4, 0.2, 0.9):
        a, b = state_at(solution, xi), state_at(rotated, xi)
        assert turned(a).velocity == pytest.approx(b.velocity, abs=1e-8)
        assert turned(a).transverse_field == pytest.approx(b.transverse_field, abs=1e-8)
        assert a.density == pytest.approx(b.density, rel=1e-8)


def test_the_brio_wu_problem_has_a_regular_solution_with_a_half_turn_of_the_field() -> (
    None
):
    """
    The problem is coplanar.

    Its regular solution turns the field in one Alfvén wave, and it satisfies the
    conditions of every wave it has.
    """
    left = MhdState(1.0, (0.0, 0.0, 0.0), (1.0, 0.0), 1.0)
    right = MhdState(0.125, (0.0, 0.0, 0.0), (-1.0, 0.0), 0.1)
    solution = solve_mhd_riemann(left, right, 0.75, 2.0)

    assert solution.kinds == (
        "fast_fan",
        "rotation",
        "slow_shock",
        "contact",
        "slow_shock",
        "rotation",
        "fast_fan",
    )
    before = state_at(solution, -0.5)
    assert before.transverse_field[0] > 0.0
    after = state_at(solution, 0.0)
    assert after.transverse_field[0] < 0.0
    speed = wave_speeds(solution)[2][1]
    qa, fa = conserved_and_flux(state_at(solution, speed - 1e-7), 0.75, 2.0)
    qb, fb = conserved_and_flux(state_at(solution, speed + 1e-7), 0.75, 2.0)
    assert np.abs(speed * (qb - qa) - (fb - fa)).max() < 1e-7


def test_two_equal_states_have_a_uniform_solution() -> None:
    state = MhdState(1.3, (0.2, -0.1, 0.3), (0.5, 0.4), 0.9)
    solution = solve_mhd_riemann(state, state, 0.8, GAMMA)

    fields = solution.sample(torch.linspace(-3.0, 3.0, 9, dtype=torch.float64))

    assert torch.allclose(fields["density"], torch.full((9,), 1.3, dtype=torch.float64))
    assert torch.allclose(
        fields["magnetic_field"][..., 1], torch.full((9,), 0.5, dtype=torch.float64)
    )


def test_the_mesh_function_returns_the_fields_on_the_mesh_in_its_dtype() -> None:
    x = torch.linspace(0.0, 1.0, 33, dtype=torch.float32)

    fields = exact_mhd_riemann(
        TORRILHON_LEFT, TORRILHON_RIGHT, TORRILHON_BX, GAMMA, x, 0.5, 0.2
    )

    assert fields is not None
    assert fields["density"].shape == (33,)
    assert fields["velocity"].shape == (33, 3)
    assert fields["magnetic_field"].shape == (33, 3)
    assert fields["pressure"].dtype == torch.float32
    assert torch.equal(fields["x"], x)
    assert torch.all(fields["magnetic_field"][..., 0] == TORRILHON_BX)
    assert (
        exact_mhd_riemann(
            TORRILHON_LEFT, TORRILHON_RIGHT, TORRILHON_BX, GAMMA, x, 0.5, 0.0
        )
        is None
    )


def test_the_solution_on_a_mesh_is_the_one_on_the_rays() -> None:
    x = torch.linspace(-0.5, 1.5, 41, dtype=torch.float64)
    t, x0 = 0.4, 0.3
    solution = solve_mhd_riemann(TORRILHON_LEFT, TORRILHON_RIGHT, TORRILHON_BX, GAMMA)

    fields = exact_mhd_riemann(
        TORRILHON_LEFT, TORRILHON_RIGHT, TORRILHON_BX, GAMMA, x, x0, t
    )

    assert fields is not None
    rays = solution.sample((x - x0) / t)
    assert torch.equal(fields["density"], rays["density"])
    assert torch.equal(fields["magnetic_field"], rays["magnetic_field"])


@pytest.mark.parametrize(
    ("left", "right", "bx", "gamma", "message"),
    [
        (TORRILHON_LEFT, TORRILHON_RIGHT, 0.0, GAMMA, "normal field is zero"),
        (TORRILHON_LEFT, TORRILHON_RIGHT, TORRILHON_BX, 1.0, "must exceed 1"),
        (
            MhdState(-1.0, (0, 0, 0), (1.0, 0.0), 1.0),
            TORRILHON_RIGHT,
            TORRILHON_BX,
            GAMMA,
            "positive density",
        ),
        (
            TORRILHON_LEFT,
            MhdState(1.0, (0, 0, 0), (1.0, 0.0), 0.0),
            TORRILHON_BX,
            GAMMA,
            "positive density",
        ),
        (
            TORRILHON_LEFT,
            MhdState(1.0, (0, 0, 0), (0.0, 0.0), 1.0),
            TORRILHON_BX,
            GAMMA,
            "transverse field below",
        ),
    ],
)
def test_a_problem_outside_the_domain_is_refused(
    left: MhdState, right: MhdState, bx: float, gamma: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        solve_mhd_riemann(left, right, bx, gamma)


def test_two_streams_that_leave_a_vacuum_are_refused() -> None:
    left = MhdState(1.0, (-12.0, 0.0, 0.0), (1.0, 0.0), 1.0)
    right = MhdState(1.0, (12.0, 0.0, 0.0), (1.0, 0.0), 1.0)

    with pytest.raises(MhdRiemannError):
        solve_mhd_riemann(left, right, 1.0, GAMMA)
