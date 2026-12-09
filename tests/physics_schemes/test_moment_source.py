# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The half step of the sources an LBM step carries
(neurde/physics_schemes/base/moment_source.py).

``rho u = sum f c + (F_0 + q u + rho K u) / 2`` and ``rho = sum f + q / 2``: a source is read
once, in one way, whoever its owner.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from neurde.context.numeric import Numeric
from neurde.physics_schemes.base.moment_source import (
    MAX_HALF_STEP_PASSES,
    MomentSource,
    half_step,
    settle_half_step,
    solve_response,
)

NUMERIC = Numeric(dtype=torch.float64, device=torch.device("cpu"))
GRID = (5, 4)


def state(dim: int, seed: int = 0) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return {
        "density": 1.0 + torch.rand(2, 1, *GRID, generator=generator).double(),
        "momentum_density": torch.randn(2, dim, *GRID, generator=generator).double(),
    }


def field(dim: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(2, dim, *GRID, generator=generator).double()


def read(moments: dict[str, torch.Tensor], source: MomentSource):
    return half_step(moments, source, mass_observable="density", numeric=NUMERIC)


def test_a_force_moves_the_momentum_by_half_of_it_and_leaves_the_mass() -> None:
    moments, force = state(2), field(2, 1)

    half = read(moments, MomentSource(force=force))

    torch.testing.assert_close(
        half["momentum_density"], moments["momentum_density"] + 0.5 * force
    )
    assert half["density"] is moments["density"]


def test_a_mass_source_is_xiaos_half_step_of_the_density_and_the_velocity() -> None:
    """
    ``rho = sum f + q / 2``, ``u = (sum f c + F / 2) / sum f`` (Eqs.

    16-18).
    """
    moments, force = state(2), field(2, 1)
    mass = (
        1e-2
        * torch.randn(2, 1, *GRID, generator=torch.Generator().manual_seed(2)).double()
    )

    half = read(moments, MomentSource(mass=mass, force=force))

    torch.testing.assert_close(half["density"], moments["density"] + 0.5 * mass)
    velocity = half["momentum_density"] / half["density"]
    torch.testing.assert_close(
        velocity, (moments["momentum_density"] + 0.5 * force) / moments["density"]
    )


def test_a_rotation_is_the_trapezoid_rule_of_a_turn_that_keeps_the_speed() -> None:
    """``u = (I - f R / 2)^-1 w`` with ``R = [[0, 1], [-1, 0]]``: ``(w_x + f w_y / 2,
    w_y - f w_x / 2) / (1 + f^2 / 4)``, and the speed is the speed of ``w`` scaled by
    ``1 / sqrt(1 + f^2 / 4)``, the same in every cell."""
    moments = state(2)
    rate = 0.3
    turn = torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64)
    response = (rate * turn).reshape(1, 2, 2, 1, 1)

    half = read(moments, MomentSource(response=response))

    w = moments["momentum_density"]
    half_rate = 0.5 * rate
    expected = torch.stack(
        (w[:, 0] + half_rate * w[:, 1], w[:, 1] - half_rate * w[:, 0]), dim=1
    ) / (1.0 + half_rate**2)
    torch.testing.assert_close(half["momentum_density"], expected)
    ratio = half["momentum_density"].norm(dim=1) / w.norm(dim=1)
    torch.testing.assert_close(
        ratio, torch.full_like(ratio, (1 + half_rate**2) ** -0.5)
    )


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_the_velocity_it_reads_is_the_one_the_half_step_is_taken_at(dim: int) -> None:
    """Whatever the sources: ``rho u`` solves ``rho u = sum f c + (F_0 + q u + rho K u) / 2``
    with ``rho = sum f + q / 2`` the density the half step reaches, ``K`` an acceleration
    per unit velocity that varies by cell."""
    moments, force = state(dim), field(dim, 1)
    mass = (
        0.05
        * torch.rand(2, 1, *GRID, generator=torch.Generator().manual_seed(3)).double()
    )
    response = (
        0.4
        * torch.randn(
            2, dim, dim, *GRID, generator=torch.Generator().manual_seed(4)
        ).double()
    )

    half = read(moments, MomentSource(mass=mass, force=force, response=response))

    density, momentum = half["density"], half["momentum_density"]
    velocity = momentum / density
    acceleration = torch.einsum("bac...,bc...->ba...", response, velocity)
    residual = momentum - (
        moments["momentum_density"]
        + 0.5 * (force + mass * velocity + density * acceleration)
    )
    assert float(residual.abs().max()) < 1e-12


def test_a_density_that_went_to_zero_or_negative_gives_a_finite_velocity() -> None:
    moments = state(2)
    moments["density"] = -moments["density"]
    moments["density"][:, :, 0, 0] = 0.0
    mass = 1e-2 * torch.ones(2, 1, *GRID, dtype=torch.float64)
    response = (
        0.3 * torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64)
    ).reshape(1, 2, 2, 1, 1)

    half = read(moments, MomentSource(mass=mass, force=field(2, 1), response=response))

    assert bool(torch.isfinite(half["momentum_density"]).all())


def test_the_sources_of_a_physics_add_and_an_empty_source_is_the_zero() -> None:
    one, two = field(2, 1), field(2, 2)
    a = MomentSource(force=one)
    b = MomentSource(force=two, mass=torch.ones(2, 1, *GRID, dtype=torch.float64))

    both = a + MomentSource() + b

    torch.testing.assert_close(both.force, one + two)
    assert both.mass is b.mass
    assert both.response is None
    assert (MomentSource() + MomentSource()).empty
    assert not both.empty
    assert (MomentSource() + a).force is one


def test_an_energy_source_moves_the_energy_density_by_half_of_it_and_nothing_else() -> (
    None
):
    moments = {**state(2), "energy_density": 1.0 + field(1, 4).abs()}
    energy = field(1, 5)

    half = read(moments, MomentSource(energy=energy))

    torch.testing.assert_close(
        half["energy_density"], moments["energy_density"] + 0.5 * energy
    )
    assert half["density"] is moments["density"]
    assert half["momentum_density"] is moments["momentum_density"]


def test_the_energy_of_two_sources_adds() -> None:
    first, second = field(1, 6), field(1, 7)

    both = MomentSource(energy=first) + MomentSource(force=field(2, 8))
    both = both + MomentSource(energy=second)

    torch.testing.assert_close(both.energy, first + second)


def test_an_energy_source_survives_the_response_being_taken_into_the_force() -> None:
    moments, energy = state(2), field(1, 9)
    rotation = torch.tensor([[0.0, 0.1], [-0.1, 0.0]], dtype=torch.float64)

    at_rest = MomentSource(
        force=field(2, 10), response=rotation.reshape(1, 2, 2, 1, 1), energy=energy
    ).at_state(moments["density"], moments["momentum_density"])

    assert at_rest.response is None
    torch.testing.assert_close(at_rest.energy, energy)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_solving_a_response_is_the_fixed_point_of_the_trapezoid_rule(dim: int) -> None:
    """``x = state + part (increment + K x)`` to roundoff, for a field of matrices."""
    generator = torch.Generator().manual_seed(dim)
    state, increment = field(dim, 11), field(dim, 12)
    response = 0.3 * torch.randn(2, dim, dim, *GRID, generator=generator).double()

    solved = solve_response(state, increment, response, part=0.7)

    follow = (response * solved.unsqueeze(1)).sum(dim=2)
    torch.testing.assert_close(
        solved, state + 0.7 * (increment + follow), rtol=0.0, atol=1e-13
    )


def test_solving_a_rotation_with_no_increment_keeps_the_speed_of_the_trapezoid_turn() -> (
    None
):
    """``(I - h K)^-1 (I + h K)`` of a rotation is a turn: it changes the direction of a
    vector and not its length (the explicit rule ``I + h K`` grows it)."""
    rate, part = 0.05, 0.5
    response = rate * torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64)
    response = response.reshape(1, 2, 2, 1, 1)
    velocity = field(2, 13)

    turned = solve_response(
        velocity + part * (response * velocity.unsqueeze(1)).sum(dim=2),
        None,
        response,
        part=part,
    )

    torch.testing.assert_close(
        turned.norm(dim=1), velocity.norm(dim=1), rtol=1e-13, atol=0
    )


def quadratic_drag(
    linear: float, quadratic: float, *, slope: bool = True
) -> Callable[[dict[str, torch.Tensor]], MomentSource]:
    """``F = -rho (a + b |u|) u`` as a source read at the velocity of the moments it is
    given, as a forcing law states it: the slope ``K = -(a + b |u|) I - b u u^T / |u|`` as
    the response when *slope*, and the force that is left of ``F`` once ``rho K u`` is taken
    out (all of it, when there is none)."""

    def read(moments: dict[str, torch.Tensor]) -> MomentSource:
        density, momentum = moments["density"], moments["momentum_density"]
        velocity = momentum / density
        speed = velocity.square().sum(dim=1, keepdim=True).sqrt()
        coefficient = linear + quadratic * speed
        if not slope:
            return MomentSource(force=-density * coefficient * velocity, implicit=True)
        dim = velocity.shape[1]
        identity = torch.eye(dim, dtype=velocity.dtype).reshape(1, dim, dim, 1, 1)
        outer = velocity.unsqueeze(2) * velocity.unsqueeze(1)
        response = -coefficient.unsqueeze(1) * identity - (
            quadratic * outer / speed.unsqueeze(1)
        )
        follow = density * (response * velocity.unsqueeze(1)).sum(dim=2)
        return MomentSource(
            force=-density * coefficient * velocity - follow,
            response=response,
            implicit=True,
        )

    return read


@pytest.mark.parametrize(
    ("linear", "quadratic"),
    [(0.1, 0.5), (0.5, 8.0), (3.0, 40.0)],
    ids=["mild", "stiff", "very_stiff"],
)
def test_a_nonlinear_source_settles_on_the_trapezoid_rule(
    linear: float, quadratic: float
) -> None:
    """``rho u = sum f c + F(u) / 2`` exactly, the velocity the source is read at being
    the one the half step lands on; one read at the populations' own velocity (lagged)
    is off by the change of the coefficient across the step."""
    moments = state(2)
    drag = quadratic_drag(linear, quadratic)
    reads: list[int] = []

    def source_at(at: dict[str, torch.Tensor]) -> MomentSource:
        reads.append(1)
        return drag(at)

    lagged = read(moments, source_at(moments))
    reads.clear()

    settled = settle_half_step(
        moments,
        lagged,
        MomentSource(),
        source_at,
        mass_observable="density",
        numeric=NUMERIC,
    )
    assert len(reads) <= 8, "Newton's passes, not a fixed-point iteration's"

    density = settled["density"]
    velocity = settled["momentum_density"] / density
    force = drag(settled)
    target = moments["momentum_density"] + 0.5 * (
        force.force
        + density * torch.einsum("bijxy,bjxy->bixy", force.response, velocity)
    )
    torch.testing.assert_close(
        settled["momentum_density"], target, rtol=1e-12, atol=1e-12
    )
    assert (
        float((lagged["momentum_density"] - settled["momentum_density"]).abs().max())
        > 1e-3
    )


def test_a_response_that_is_not_the_slope_still_reaches_the_same_state() -> None:
    """A source that states no response (``K = 0``) iterates on its force, linearly: it
    reaches the state of the slope to the square root of the roundoff, not beyond."""
    moments = state(2)
    with_slope, without = (
        quadratic_drag(0.3, 0.2),
        quadratic_drag(0.3, 0.2, slope=False),
    )

    a, b = (
        settle_half_step(
            moments,
            read(moments, drag(moments)),
            MomentSource(),
            drag,
            mass_observable="density",
            numeric=NUMERIC,
        )
        for drag in (with_slope, without)
    )

    torch.testing.assert_close(
        a["momentum_density"], b["momentum_density"], rtol=1e-6, atol=1e-7
    )


def test_a_source_whose_passes_do_not_settle_is_refused_not_cut_short() -> None:
    """A drag far too strong for a slope-free iteration (``x = m - 25 x |x|`` grows) is a
    ``RuntimeError`` after the guard, not a velocity that stopped moving by accident."""
    moments = state(2)
    source_at = quadratic_drag(0.0, 50.0, slope=False)

    with pytest.raises(RuntimeError, match=f"{MAX_HALF_STEP_PASSES} passes"):
        settle_half_step(
            moments,
            moments,
            MomentSource(),
            source_at,
            mass_observable="density",
            numeric=NUMERIC,
        )
