# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/lbm/collisions/mrt/mrt.py` with ``sigma``: the hybrid recursive
regularized collision [@Jacob2018].

Oracles that share no code with the collision: the recursive regularized collision of
[@Hosseini2019b] written from the lattice weights with the stress of the
hybrid (and the central difference written as two ``roll`` calls), and the exact discrete
decay of a shear wave from the two-mode algebra of the streaming.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from neurde.config.common.collision import COLLISION_CONFIGS
from neurde.context.identity import Identity
from neurde.kinetic.polynomials.hermite.basis import hermite_polynomials
from neurde.lattice import Lattice
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.collisions.mrt.mrt import MRT
from pydantic import ValidationError
from tests.solver.lbm.collisions.mrt.test_mrt import (
    collide,
    mrt,
    populations,
    without_mass_and_momentum,
)
from tests.support.cases import compose_case
from tests.support.fields import lattice_carrier
from tests.support.obstacles import case_with_walls
from tests.support.physics import lattice
from tests.support.solvers import (
    fresh_solver_for,
    rollout_populations_and_observables,
)

SHIFTS = [pytest.param(None, id="unshifted"), pytest.param([0.3, -0.2], id="shifted")]
ROUND_OFF = 1e-12


def state(owner: Lattice) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(F, Feq, time_scale)`` with no mass and no momentum in the departure, so the
    departure's central stress is the one at rest."""
    F, feq, tau = populations(owner)
    return feq + without_mass_and_momentum(F - feq, owner), feq, tau


def hybrid_recursive_regularized(
    owner: Lattice,
    F: torch.Tensor,
    feq: torch.Tensor,
    tau: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """
    The recursive regularized collision of [@Hosseini2019b, Eqs. 28-32].

    It has the second-order coefficient
    ``sigma a + (1 - sigma) (-2 rho theta tau S)``, ``S`` the central difference of the
    velocity on the periodic grid of the state (D2Q9).
    """
    nodes = torch.tensor(owner.spec.nodes, dtype=torch.float64)
    theta = owner.reference_temperature
    x = nodes / theta**0.5
    departure = F - feq
    rho = F.sum(1, keepdim=True)
    u = torch.einsum("bq...,qd->bd...", F, owner.velocities) / rho
    u_star = (u - owner.shifts.view(1, -1, 1, 1)) / theta**0.5

    def coefficient(i: int, j: int) -> torch.Tensor:
        row = hermite_polynomials(x[:, 0], 2)[i] * hermite_polynomials(x[:, 1], 2)[j]
        return torch.einsum("bq...,q->b...", departure, row)

    def strain(a: int, b: int) -> torch.Tensor:
        """``d_a u_b + d_b u_a`` by the central difference."""

        def derivative(field: torch.Tensor, axis: int) -> torch.Tensor:
            return (field.roll(-1, dims=1 + axis) - field.roll(1, dims=1 + axis)) / 2

        return derivative(u[:, b], a) + derivative(u[:, a], b)

    def mix(own: torch.Tensor, a: int, b: int) -> torch.Tensor:
        finite_difference = -rho[:, 0] * tau[:, 0] * strain(a, b)  # a_ab / theta
        return sigma * own + (1 - sigma) * finite_difference

    a2_xx, a2_yy, a2_xy = (
        mix(coefficient(2, 0), 0, 0),
        mix(coefficient(0, 2), 1, 1),
        mix(coefficient(1, 1), 0, 1),
    )
    ux, uy = u_star[:, 0], u_star[:, 1]
    a3_xyy = ux * a2_yy + 2 * uy * a2_xy
    a3_xxy = uy * a2_xx + 2 * ux * a2_xy
    a4_xxyy = uy * a3_xxy + ux**2 * a2_yy + 2 * ux * uy * a2_xy
    modes = {
        (2, 0): a2_xx,
        (0, 2): a2_yy,
        (1, 1): a2_xy,
        (2, 1): a3_xxy,
        (1, 2): a3_xyy,
        (2, 2): a4_xxyy,
    }
    f_one = torch.zeros_like(F)
    for (i, j), a in modes.items():
        row = hermite_polynomials(x[:, 0], 2)[i] * hermite_polynomials(x[:, 1], 2)[j]
        factor = owner.static_weights * row / (math.factorial(i) * math.factorial(j))
        f_one = f_one + factor.view(1, -1, 1, 1) * a[:, None]
    return feq + (1 - 1 / tau) * f_one


@pytest.mark.parametrize("shifts", SHIFTS)
@pytest.mark.parametrize("sigma", [0.0, 0.5, 0.98])
def test_the_collision_is_the_recursive_one_of_the_hybrid_stress(
    shifts: list[float] | None, sigma: float
) -> None:
    owner = lattice("D2Q9", shifts=shifts)
    F, feq, tau = state(owner)

    got = collide(mrt(owner, basis="central_hermite", sigma=sigma), F, feq, tau)

    want = hybrid_recursive_regularized(owner, F, feq, tau, sigma)
    torch.testing.assert_close(got, want, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("shifts", SHIFTS)
def test_a_weight_of_one_is_the_recursive_regularized_collision(
    shifts: list[float] | None,
) -> None:
    owner = lattice("D2Q9", shifts=shifts)
    F, feq, tau = state(owner)

    hybrid = collide(mrt(owner, basis="central_hermite", sigma=1.0), F, feq, tau)

    plain = collide(mrt(owner, basis="central_hermite"), F, feq, tau)
    torch.testing.assert_close(hybrid, plain, rtol=0.0, atol=ROUND_OFF)


def test_a_state_whose_stress_is_the_finite_difference_one_is_left_alone_by_the_weight() -> (
    None
):
    """Where the populations' own stress is ``-2 rho theta tau S`` already, the mix is
    that stress whatever the weight: the departure holds only the stress (built from
    the weights and the Hermite polynomials), its velocity is the equilibrium's."""
    owner = lattice("D2Q9")
    _, feq, tau = state(owner)
    nodes = torch.tensor(owner.spec.nodes, dtype=torch.float64)
    x = nodes / owner.reference_temperature**0.5
    rho = feq.sum(1, keepdim=True)
    u = torch.einsum("bq...,qd->bd...", feq, owner.velocities) / rho

    def strain(a: int, b: int) -> torch.Tensor:
        def derivative(field: torch.Tensor, axis: int) -> torch.Tensor:
            return (field.roll(-1, dims=1 + axis) - field.roll(1, dims=1 + axis)) / 2

        return derivative(u[:, b], a) + derivative(u[:, a], b)

    departure = torch.zeros_like(feq)
    for (i, j), (a, b) in {(2, 0): (0, 0), (0, 2): (1, 1), (1, 1): (0, 1)}.items():
        row = hermite_polynomials(x[:, 0], 2)[i] * hermite_polynomials(x[:, 1], 2)[j]
        factor = owner.static_weights * row / (math.factorial(i) * math.factorial(j))
        stress = -rho[:, 0] * tau[:, 0] * strain(a, b)
        departure = departure + factor.view(1, -1, 1, 1) * stress[:, None]
    consistent = feq + departure

    mixed = collide(
        mrt(owner, basis="central_hermite", sigma=0.3), consistent, feq, tau
    )

    plain = collide(mrt(owner, basis="central_hermite"), consistent, feq, tau)
    torch.testing.assert_close(mixed, plain, rtol=0.0, atol=1e-13)
    unlike = collide(
        mrt(owner, basis="central_hermite", sigma=0.3), feq + 0 * departure, feq, tau
    )
    assert (
        float(
            (unlike - collide(mrt(owner, basis="central_hermite"), feq, feq, tau))
            .abs()
            .max()
        )
        > 1e-6
    )


def test_on_a_forced_step_the_departure_is_measured_from_the_equilibrium_of_the_state() -> (
    None
):
    """``Feq`` carries the force's half step; the stress the mix replaces is the
    populations' own, the departure from the equilibrium of their moments."""
    owner = lattice("D2Q9")
    F, state_equilibrium, tau = state(owner)
    generator = torch.Generator().manual_seed(7)
    kick = torch.rand(state_equilibrium.shape, generator=generator, dtype=torch.float64)
    shifted = state_equilibrium + 0.01 * kick * owner.static_weights.view(1, -1, 1, 1)
    sigma = 0.4

    def run(
        collision: Any,  # noqa: ANN401
        **kwargs: torch.Tensor,
    ) -> torch.Tensor:
        fields = lattice_carrier(
            {}, {"F": F.clone(), "Feq": shifted}, {"time_scale": tau}
        )
        collision(fields, dist_label="F", **kwargs)
        return fields.dists["F_collided"]

    hybrid = run(
        mrt(owner, basis="central_hermite", sigma=sigma),
        state_equilibrium=state_equilibrium,
    )

    plain = run(
        mrt(owner, basis="central_hermite"), state_equilibrium=state_equilibrium
    )
    mixed = hybrid_recursive_regularized(owner, F, state_equilibrium, tau, sigma)
    recursive = hybrid_recursive_regularized(owner, F, state_equilibrium, tau, 1.0)
    torch.testing.assert_close(
        hybrid - plain, mixed - recursive, rtol=1e-11, atol=1e-13
    )


def test_the_hybrid_correction_moves_no_mass_or_momentum() -> None:
    owner = lattice("D2Q9", shifts=[0.3, -0.2])
    F, feq, tau = state(owner)
    nodes = torch.tensor(owner.spec.nodes, dtype=torch.float64)

    hybrid = collide(mrt(owner, basis="central_hermite", sigma=0.4), F, feq, tau)
    plain = collide(mrt(owner, basis="central_hermite"), F, feq, tau)

    difference = hybrid - plain
    assert float(difference.sum(1).abs().max()) < ROUND_OFF
    assert (
        float(torch.einsum("bq...,qd->bd...", difference, nodes).abs().max())
        < ROUND_OFF
    )


@pytest.mark.parametrize("name", ["D2Q9", "D3Q27"])
def test_the_hybrid_collision_does_not_prefer_an_axis(name: str) -> None:
    owner = lattice(name)
    F, feq, tau = state(owner)
    collision = mrt(owner, basis="central_hermite", sigma=0.4)
    nodes = torch.tensor(owner.spec.nodes, dtype=torch.float64)
    # swap the first two axes: the links, the cells and the collision commute
    swap = torch.tensor(
        [
            int(
                (
                    (nodes - nodes[q][[1, 0, *range(2, nodes.shape[1])]]).abs().sum(-1)
                ).argmin()
            )
            for q in range(owner.Q)
        ]
    )
    spatial_swap = (0, 1, 3, 2, *range(4, F.ndim))

    got = collide(collision, F, feq, tau)
    swapped = collide(
        collision,
        F[:, swap].permute(spatial_swap),
        feq[:, swap].permute(spatial_swap),
        tau.permute(spatial_swap),
    )

    torch.testing.assert_close(
        swapped, got[:, swap].permute(spatial_swap), rtol=1e-11, atol=1e-13
    )


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"type": "MRT", "basis": "hermite", "sigma": 0.9}, "central_hermite"),
        ({"type": "MRT", "basis": "orthogonal", "sigma": 0.9}, "central_hermite"),
        ({"type": "MRT", "basis": "central_hermite", "sigma": 1.5}, r"\[0, 1\]"),
        ({"type": "MRT", "basis": "central_hermite", "sigma": -0.1}, r"\[0, 1\]"),
        ({"type": "BGK", "sigma": 0.9}, "Extra inputs are not permitted"),
        (
            {"type": "KBC", "basis": "central_hermite", "sigma": 0.9},
            "Extra inputs are not permitted",
        ),
    ],
)
def test_the_weight_belongs_to_the_central_hermite_mrt_collision(
    fields: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        COLLISION_CONFIGS.validate(fields)


def test_the_weight_moves_the_identity_key_and_a_collision_without_it_keeps_its_key() -> (
    None
):
    def key(*overrides: str) -> str:
        case = compose_case(
            "testing/minimal_weakly",
            ("++case.collision.stabilizer=null", *overrides),
        )
        return Identity.from_run(case).key

    recursive = key("collision@case.collision=recursive_regularized")
    keys = {
        recursive,
        key("collision@case.collision=hrr"),
        key("collision@case.collision=hrr", "++case.collision.sigma=0.9"),
    }

    assert len(keys) == 3
    assert key("collision@case.collision=recursive_regularized") == recursive


SHEAR_THETA = 1 / 3
SHEAR_STEPS, SHEAR_START = 300, 100


def exact_decay_rate(k: float, tau: float, sigma: float) -> float:
    """
    The decay rate of the shear wave ``u_x(y) ~ exp(i k y)`` on D2Q9 from the two modes
    that carry it, the momentum ``j`` and the stress ``m = sum c_x c_y f``, streamed
    one.

    cell along ``y``:
    ``j' = (1 - theta (1 - cos k)) j - i sin k m*`` and
    ``m' = cos k m* - i theta sin k j``, with the collision
    ``m* = (1 - 1/tau) (sigma m - (1 - sigma) i theta tau sin k j)``.
    """
    omega = 1.0 / tau
    sine, cosine = math.sin(k), math.cos(k)
    collide_ = torch.tensor(
        [
            [1.0, 0.0],
            [
                -(1 - omega) * (1 - sigma) * 1j * SHEAR_THETA * tau * sine,
                (1 - omega) * sigma,
            ],
        ],
        dtype=torch.complex128,
    )
    stream = torch.tensor(
        [
            [1 - SHEAR_THETA * (1 - cosine), -1j * sine],
            [-1j * SHEAR_THETA * sine, cosine],
        ],
        dtype=torch.complex128,
    )
    largest = torch.linalg.eigvals(stream @ collide_).abs().max()
    return -math.log(float(largest))


def shear_decay(n: int, reynolds: float, sigma: float | None) -> tuple[float, float]:
    """``(measured rate, tau)`` of the sine shear wave through the real solver."""
    extra = [] if sigma is None else [f"++case.collision.sigma={sigma}"]
    solver = fresh_solver_for(
        "testing/minimal_weakly",
        f"case.discretization.spatial.grid=[{n},{n}]",
        f"case.discretization.temporal.grid={SHEAR_STEPS}",
        f"++case.physics.parameters.reynolds={reynolds}",
        "++case.collision.stabilizer=null",
        "collision@case.collision=recursive_regularized",
        *extra,
    )
    solver = kinetic_solver_of(solver)
    y = torch.arange(n, dtype=torch.float64) / n
    wave = torch.sin(2 * math.pi * y)
    velocity = torch.zeros(1, 2, n, n, dtype=torch.float64)
    velocity[:, 0] = 0.02 * wave
    density = torch.ones(1, 1, n, n, dtype=torch.float64)
    observables = {
        "density": density,
        "velocity": velocity,
        "temperature": torch.full_like(density, solver.lattice.reference_temperature),
    }
    _, recorded = rollout_populations_and_observables(
        solver, observables, steps=SHEAR_STEPS, equilibrium_start=True
    )
    amplitude = (recorded["velocity"][0, 0] * wave).mean(dim=(-1, -2))
    rate = -math.log(float(amplitude[-1] / amplitude[SHEAR_START])) / (
        amplitude.numel() - 1 - SHEAR_START
    )
    viscosity = solver.physics.kinematic_viscosity_lattice
    assert viscosity is not None
    return rate, 0.5 + float(viscosity) / SHEAR_THETA


@pytest.mark.parametrize(
    ("n", "reynolds"), [(32, 50.0), (16, 50.0), (8, 10.0)], ids=["32", "16", "8"]
)
@pytest.mark.parametrize("sigma", [0.98, 0.5])
def test_a_shear_wave_decays_as_the_two_mode_algebra_says(
    n: int, reynolds: float, sigma: float
) -> None:
    """The rate through the solver is the eigenvalue of the streamed collision, for the
    recursive regularized collision (``sigma = 1``) and for the weight: the damping the
    finite-difference stress adds at a wavelength of 8, 16 and 32 cells."""
    measured, tau = shear_decay(n, reynolds, sigma)

    k = 2 * math.pi / n
    assert measured == pytest.approx(exact_decay_rate(k, tau, sigma), rel=2e-3)


def hybrid_fourth_order_rate(sigma: float, tau: float) -> float:
    """The ``k^4`` coefficient the hybrid adds to the decay rate of a shear wave on D2Q9
    (docs/lattice-boltzmann/collisions.qmd), ``tau`` the collision time."""
    theta = SHEAR_THETA
    return (
        (1 - sigma)
        * tau
        * theta
        * (1 - tau)
        * (2 * theta * tau**2 - theta * tau - tau + 1)
        / (2 * (sigma + tau * (1 - sigma)))
    )


@pytest.mark.parametrize("tau", [0.505, 0.55, 0.8, 1.0, 2.0])
@pytest.mark.parametrize("sigma", [0.98, 0.7])
def test_the_hybrid_adds_a_fourth_order_rate_that_changes_sign_at_tau_one(
    sigma: float, tau: float
) -> None:
    k = 0.05
    extra = exact_decay_rate(k, tau, sigma) - exact_decay_rate(k, tau, 1.0)

    assert extra / k**4 == pytest.approx(
        hybrid_fourth_order_rate(sigma, tau), rel=2e-2, abs=1e-8
    )


def test_the_hybrid_leaves_the_viscosity_alone() -> None:
    k, tau = 0.01, 0.6
    rate = exact_decay_rate(k, tau, 0.7) / k**2

    assert rate == pytest.approx(SHEAR_THETA * (tau - 0.5), rel=1e-3)


def test_the_weight_adds_damping_to_short_waves_and_leaves_long_ones() -> None:
    long_plain, _ = shear_decay(64, 50.0, None)
    long_hybrid, _ = shear_decay(64, 50.0, 0.9)
    short_plain, _ = shear_decay(8, 10.0, None)
    short_hybrid, _ = shear_decay(8, 10.0, 0.9)

    assert long_hybrid / long_plain - 1 < 1e-3
    assert short_hybrid / short_plain - 1 > 1e-2


@pytest.mark.parametrize(
    ("periodic_axes", "obstacles", "decomposed", "refused"),
    [
        (frozenset({0, 1}), False, False, False),
        (frozenset({0}), False, False, True),
        (frozenset({0, 1}), True, False, True),
        (frozenset({0, 1}), False, True, True),
    ],
    ids=["periodic", "open-axis", "obstacle", "decomposed"],
)
def test_the_weight_takes_a_periodic_domain_without_obstacles_undecomposed(
    periodic_axes: frozenset[int],
    obstacles: bool,
    decomposed: bool,
    refused: bool,
) -> None:
    collision = mrt(lattice("D2Q9"), basis="central_hermite", sigma=0.9)
    walled = case_with_walls(obstacles)

    def check() -> None:
        collision.require_domain(
            periodic_axes=periodic_axes, obstacles=walled, decomposed=decomposed
        )

    if refused:
        with pytest.raises(ValueError, match="periodic domain"):
            check()
    else:
        assert check() is None


def test_the_collision_without_a_weight_takes_any_domain() -> None:
    collision = mrt(lattice("D2Q9"), basis="central_hermite")

    assert (
        collision.require_domain(
            periodic_axes=frozenset(), obstacles=case_with_walls(True), decomposed=True
        )
        is None
    )


def test_a_domain_with_obstacles_refuses_the_weight_when_the_solver_is_built() -> None:
    with pytest.raises(ValueError, match="periodic domain"):
        fresh_solver_for(
            "ibm/sphere_link_wall",
            "collision@case.collision=hrr",
            "++case.collision.stabilizer=null",
        )


def test_the_weight_is_refused_by_a_physics_that_is_not_one_isothermal_population() -> (
    None
):
    with pytest.raises(ValueError, match="single isothermal population"):
        fresh_solver_for(
            "testing/minimal_compressible",
            "collision@case.collision=hrr",
            "++case.collision.stabilizer=null",
        )


def test_the_collision_through_the_case_carries_the_weight() -> None:
    solver = fresh_solver_for(
        "testing/minimal_weakly",
        "++case.collision.stabilizer=null",
        "collision@case.collision=hrr",
        "++case.collision.sigma=0.7",
    )

    collision = kinetic_solver_of(solver).collision

    assert isinstance(collision, MRT)
    assert collision.sigma == 0.7
