# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
``darcy_forchheimer``: the drag of a porous medium on a flow through it.

(neurde/forcing/laws/darcy_forchheimer.py), against [@Guo2002b]: the generalized
Poiseuille flow, ``nu_e / eps u'' + G - (nu / K) u - (F_eps / sqrt(K)) u^2 = 0``
([@Guo2002b, Eq. 20]), whose Darcy-Brinkman limit is [@Guo2002b, Eq. 23].
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from neurde.forcing.laws.darcy_forchheimer import DarcyForchheimer
from neurde.physics_schemes.common.viscous import ViscousPhysics
from tests.support.cases import compose_case
from tests.support.forcing import COLLISIONS
from tests.support.lbm import lbm_solver
from tests.support.porous import KOZENY
from tests.support.solvers import build_solver, rollout_from_case_initialize

CASE = "poiseuille/channel"
ROWS = 16


def law(
    *, eps: float, grain: float, force: float, forchheimer: bool = True, extra: str = ""
) -> list[str]:
    """The overrides that make the Poiseuille channel a porous medium of porosity *eps*
    with grains of *grain* cells, driven by *force*."""
    body = (
        f"{{type: darcy_forchheimer, grain_diameter: {grain}, "
        f"forchheimer: {str(forchheimer).lower()}, force: [{force}, 0.0]{extra}}}"
    )
    return [
        "~case.physics.forcing_term",
        f"+case.physics.forcing_term={body}",
        f"++case.porous_medium={{value: {eps}}}",
    ]


def paper_coefficients(
    eps: float, grain: float, kozeny: float = KOZENY
) -> tuple[float, float]:
    """
    The coefficients ``(K, F_eps)``, written as the paper writes them.

    They are those of [@Guo2002b, Eqs. 3-4].
    """
    permeability = eps**3 * grain**2 / (kozeny * (1.0 - eps) ** 2)
    return permeability, 1.75 / np.sqrt(150.0 * eps**3)


def solved(
    overrides: list[str], *, steps: int, periodic: bool = False
) -> tuple[np.ndarray, float]:
    """The streamwise velocity ``(ny,)`` the channel reaches (averaged along it), and
    the physics' viscosity."""
    run_cfg = compose_case(
        CASE,
        [
            f"case.discretization.temporal.grid={steps}",
            *overrides,
            *(
                [
                    "~case.boundary_conditions",
                    "++case.boundary_conditions={Periodic: {axes: [x, y]}}",
                ]
                if periodic
                else []
            ),
        ],
    )
    solver, discretization = build_solver(run_cfg)
    physics = lbm_solver(solver).physics
    assert isinstance(physics, ViscousPhysics)
    nu = float(physics.require_kinematic_viscosity_lattice())
    _, observables = rollout_from_case_initialize(
        solver, run_cfg, discretization, steps=steps
    )
    return observables["velocity"][0, 0, -1].mean(dim=0).numpy(), nu


def finite_difference(
    *, eps: float, grain: float, force: float, nu: float, nu_e: float, forchheimer: bool
) -> np.ndarray:
    """
    The profile with no-slip planes half a cell outside the first and last row.

    The equation is [@Guo2002b, Eq. 20]. The solution is by Newton on a grid of 800
    points, sampled at the rows.
    """
    permeability, inertia = paper_coefficients(eps, grain)
    points = 800
    spacing = ROWS / points
    y = -0.5 + spacing * (np.arange(points) + 0.5)
    laplacian = (
        np.diag(-2.0 * np.ones(points))
        + np.diag(np.ones(points - 1), 1)
        + np.diag(np.ones(points - 1), -1)
    )
    laplacian[0, 0] = laplacian[-1, -1] = -3.0
    laplacian /= spacing**2
    quadratic = inertia / np.sqrt(permeability) if forchheimer else 0.0
    u = np.zeros(points)
    for _ in range(60):
        residual = (
            nu_e / eps * laplacian @ u
            + force
            - nu / permeability * u
            - quadratic * u**2
        )
        jacobian = nu_e / eps * laplacian - np.diag(
            nu / permeability + 2.0 * quadratic * u
        )
        step = np.linalg.solve(jacobian, -residual)
        u += step
        if np.abs(step).max() < 1e-14:
            break
    return np.interp(np.arange(ROWS), y, u)


def test_a_drag_without_a_porous_medium_is_refused() -> None:
    run_cfg = compose_case(
        CASE,
        [
            "~case.physics.forcing_term",
            "+case.physics.forcing_term={type: darcy_forchheimer, grain_diameter: 8}",
        ],
    )

    with pytest.raises(ValueError, match="porous_medium"):
        build_solver(run_cfg)


@pytest.mark.parametrize("forchheimer", [False, True], ids=["darcy", "forchheimer"])
@pytest.mark.parametrize(
    ("eps", "grain"),
    [(0.3, 2.0), (0.6, 4.0), (0.9, 2.0)],
    ids=["tight", "middle", "open"],
)
def test_a_uniform_flow_settles_where_the_drive_balances_the_drag(
    eps: float, grain: float, forchheimer: bool
) -> None:
    """In a box with no walls the force is the drag, ``eps G = (eps nu / K) u + (eps F /
    sqrt K) u^2``, to roundoff, whatever the permeability (these rates are of the order of
    a step: the half step holds, an explicit force would not)."""
    force = 2.0e-4
    u, nu = solved(
        law(eps=eps, grain=grain, force=force, forchheimer=forchheimer),
        steps=1500,
        periodic=True,
    )
    permeability, inertia = paper_coefficients(eps, grain)
    linear = eps * nu / permeability
    quadratic = eps * inertia / np.sqrt(permeability) if forchheimer else 0.0
    drive = eps * force
    expected = (
        (-linear + np.sqrt(linear**2 + 4.0 * quadratic * drive)) / (2.0 * quadratic)
        if forchheimer
        else drive / linear
    )

    np.testing.assert_allclose(u, expected, rtol=1e-8)


@pytest.mark.parametrize("forchheimer", [False, True], ids=["darcy", "forchheimer"])
def test_the_response_is_the_slope_of_the_acceleration(forchheimer: bool) -> None:
    """``K = d(F / rho) / du``, the matrix, not the ratio ``F / (rho u)``: what the half
    step needs to be Newton's, checked against the derivative of the law's own force."""
    run_cfg = compose_case(
        CASE, law(eps=0.5, grain=3.0, force=0.2, forchheimer=forchheimer)
    )
    solver, _ = build_solver(run_cfg)
    forcing = lbm_solver(solver).forcing_term
    assert isinstance(forcing, DarcyForchheimer)
    density = torch.full((1, 1, 1, 1), 1.3, dtype=torch.float64)
    porosity = torch.full((1, 1, 1, 1), 0.5, dtype=torch.float64)

    def acceleration(velocity: torch.Tensor) -> torch.Tensor:
        observables = {
            "density": density,
            "velocity": velocity,
            "porosity": porosity,
        }
        sources, _ = forcing.calculate_sources(observables, dt=0.0, step=0, state=None)
        return (sources["momentum"] / density).reshape(2)

    velocity = torch.tensor([0.03, -0.05], dtype=torch.float64).reshape(1, 2, 1, 1)
    response = forcing.acceleration_response(
        {"density": density, "velocity": velocity, "porosity": porosity}
    )
    assert response is not None

    slope = torch.autograd.functional.jacobian(acceleration, velocity).reshape(2, 2)

    torch.testing.assert_close(response.reshape(2, 2), slope, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("collision", COLLISIONS)
def test_a_stiff_quadratic_drag_follows_the_trapezoid_rule_solved_not_lagged(
    collision: str,
) -> None:
    """With ``F(u) = eps G - a u - b u^2`` the trapezoid rule is ``u' = u + (F(u) + F(u')) /
    2``, whose root the half step finds by reading the law again at the velocity it lands
    on (Newton), to roundoff at every step, at rates of the order of a step (``a`` 0.77,
    ``b`` 1.2), through every collision. Read once at the populations' own velocity the
    step is off by the change of the coefficient across it."""
    eps, grain, force = 0.5, 3.0, 0.2
    permeability, inertia = paper_coefficients(eps, grain)
    overrides = [*law(eps=eps, grain=grain, force=force), *COLLISIONS[collision]]
    _, nu = solved(overrides, steps=1, periodic=True)
    linear = eps * nu / permeability
    quadratic = eps * inertia / np.sqrt(permeability)
    drive = eps * force

    u = 0.0
    for steps in range(1, 7):
        explicit = u * (1.0 - linear / 2.0) - quadratic / 2.0 * u**2 + drive
        c = 1.0 + linear / 2.0
        u = 2.0 * explicit / (c + np.sqrt(c**2 + 2.0 * quadratic * explicit))
        got, _ = solved(overrides, steps=steps, periodic=True)

        np.testing.assert_allclose(got, u, rtol=1e-9)


def test_the_permeability_takes_the_constant_the_case_states() -> None:
    """Carman's 180 in place of Ergun's 150 makes the medium 6/5 as tight: the Darcy
    flow under the same drive is 5/6 of the one at 150."""
    eps, grain, force = 0.6, 4.0, 2.0e-4
    u, nu = solved(
        law(
            eps=eps,
            grain=grain,
            force=force,
            forchheimer=False,
            extra=", kozeny_constant: 180",
        ),
        steps=1500,
        periodic=True,
    )
    permeability, _ = paper_coefficients(eps, grain, kozeny=180.0)

    np.testing.assert_allclose(u, eps * force * permeability / (eps * nu), rtol=1e-8)


def test_a_flow_starting_at_rest_approaches_the_balance_by_the_trapezoid_rule() -> None:
    """``u_n = (eps G / a)(1 - r^n)`` with ``r = (1 - a/2)/(1 + a/2)``, the half step of the
    drag, which is the decay ``exp(-a n)`` to ``a^3/12`` per step."""
    eps, grain, force, steps = 0.5, 4.0, 1.0e-4, 10
    u, nu = solved(
        law(eps=eps, grain=grain, force=force, forchheimer=False),
        steps=steps,
        periodic=True,
    )
    permeability, _ = paper_coefficients(eps, grain)
    rate = eps * nu / permeability
    ratio = (1.0 - rate / 2.0) / (1.0 + rate / 2.0)

    np.testing.assert_allclose(u, eps * force / rate * (1.0 - ratio**steps), rtol=1e-8)
    assert u[0] == pytest.approx(
        eps * force / rate * (1.0 - np.exp(-rate * steps)), rel=0.03
    )


@pytest.mark.parametrize(
    ("grain", "forchheimer", "steps"),
    [(40.0, False, 4000), (200.0, True, 4000)],
    ids=["darcy_brinkman", "forchheimer"],
)
def test_the_channel_reaches_the_generalized_poiseuille_profile(
    grain: float, forchheimer: bool, steps: int
) -> None:
    """The profile of [@Guo2002b] between two walls, to the 1 % the rows resolve (the
    error falls by four on each doubling of them: 0.99, 0.28, 0.07 %)."""
    eps, force = 0.5, 1.0e-4 if grain > 100 else 3.0e-5
    u, nu = solved(
        law(eps=eps, grain=grain, force=force, forchheimer=forchheimer), steps=steps
    )
    exact = finite_difference(
        eps=eps, grain=grain, force=force, nu=nu, nu_e=nu, forchheimer=forchheimer
    )

    assert np.abs(u - exact).max() < 1.2e-2 * exact.max()


def test_the_quadratic_drag_slows_the_flow_the_linear_one_leaves() -> None:
    """The Forchheimer term is the difference between these two runs, 17 % of the
    peak."""
    darcy, _ = solved(
        law(eps=0.5, grain=200.0, force=1.0e-4, forchheimer=False), steps=4000
    )
    both, _ = solved(law(eps=0.5, grain=200.0, force=1.0e-4), steps=4000)

    assert both.max() < 0.88 * darcy.max()


def test_the_drag_composes_with_a_viscosity_closure_of_the_medium() -> None:
    """
    ``bruggeman`` (exponent 1) makes the transport viscosity ``nu / eps``, and the drag
    keeps the fluid's own ``nu``.

    The profile is that of [@Guo2002b, Eq. 20] with ``nu_e = nu / eps``.
    """
    eps, grain, force = 0.5, 40.0, 3.0e-5
    u, nu = solved(
        [
            *law(eps=eps, grain=grain, force=force),
            "+case.subgrid.effective={type: bruggeman, exponent: 1.0}",
        ],
        steps=4000,
    )
    exact = finite_difference(
        eps=eps,
        grain=grain,
        force=force,
        nu=nu,
        nu_e=nu / eps,
        forchheimer=True,
    )

    assert np.abs(u - exact).max() < 1.2e-2 * exact.max()
