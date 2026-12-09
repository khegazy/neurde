# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The exact Euler Riemann solver's branches (`neurde/reference/riemann/euler_1d.py`)."""

from __future__ import annotations

import pytest
import torch
from neurde.reference.riemann import exact_riemann


def test_exact_riemann_vacuum_branch():
    x = torch.linspace(0.0, 1.0, 64, dtype=torch.float64)
    out = exact_riemann(
        rhoL=1.0,
        uL=-2.0,
        pL=0.1,
        rhoR=1.0,
        uR=2.0,
        pR=0.1,
        gamma=1.4,
        x=x,
        x0=0.5,
        t=0.2,
    )
    assert out is not None
    assert (out["density"] == 0.0).any()


def test_exact_riemann_strong_jet():
    x = torch.linspace(0.0, 1.0, 128, dtype=torch.float64)
    out = exact_riemann(
        rhoL=5.0,
        uL=30.0,
        pL=0.4127,
        rhoR=0.5,
        uR=0.0,
        pR=0.4127,
        gamma=1.4,
        x=x,
        x0=0.1,
        t=0.1,
    )
    assert out is not None
    assert torch.isfinite(out["density"]).all()
    assert out["density"].min() > 0.0
    assert out["pressure"].min() > 0.0


GAMMA = 1.4
PROBLEMS = {
    "sod": dict(rhoL=1.0, uL=0.0, pL=1.0, rhoR=0.125, uR=0.0, pR=0.1),
    "two_rarefactions": dict(rhoL=1.0, uL=-2.0, pL=0.4, rhoR=1.0, uR=2.0, pR=0.4),
    "two_shocks": dict(
        rhoL=5.99924, uL=19.5975, pL=460.894, rhoR=5.99242, uR=-6.19633, pR=46.095
    ),
    "left_shock_right_rarefaction": dict(
        rhoL=1.0, uL=0.0, pL=1000.0, rhoR=1.0, uR=0.0, pR=0.01
    ),
    "vacuum": dict(rhoL=1.0, uL=-2.0, pL=0.1, rhoR=0.5, uR=3.0, pR=0.1),
    "jet": dict(rhoL=5.0, uL=30.0, pL=0.4127, rhoR=0.5, uR=0.0, pR=0.4127),
}
TIMES = {"two_shocks": 0.035, "left_shock_right_rarefaction": 0.012, "jet": 0.05}


def solved(problem: dict[str, float], x: torch.Tensor, t: float, x0: float = 0.5):
    out = exact_riemann(**problem, gamma=GAMMA, x=x, x0=x0, t=t)
    assert out is not None
    return out


def test_sod_star_state_is_the_published_one():
    # [@Toro2009, Test 1]: p* = 0.30313, u* = 0.92745, rho*_L = 0.42632, rho*_R = 0.26557.
    x = torch.tensor([0.5 + 0.25 * 0.5, 0.5 + 0.25 * 1.2], dtype=torch.float64)
    out = solved(PROBLEMS["sod"], x, t=0.25)
    torch.testing.assert_close(
        out["pressure"],
        torch.full_like(x, 0.30313017805064707),
        rtol=0,
        atol=1e-12,
    )
    torch.testing.assert_close(
        out["velocity"], torch.full_like(x, 0.9274526200489498), rtol=0, atol=1e-12
    )
    torch.testing.assert_close(
        out["density"],
        torch.tensor([0.42631942817849544, 0.26557371170530714], dtype=torch.float64),
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize("name", PROBLEMS)
def test_the_solution_conserves_mass_momentum_and_energy(name: str):
    """The waves stay inside the domain, so the integrals are the initial ones."""
    t = TIMES.get(name, 0.15)
    x = torch.linspace(-3.0, 4.0, 400_001, dtype=torch.float64)
    q = PROBLEMS[name]
    out = solved(q, x, t)
    rho, u, p = out["density"], out["velocity"], out["pressure"]
    conserved = torch.stack((rho, rho * u, p / (GAMMA - 1.0) + 0.5 * rho * u**2))
    initial = torch.stack(
        [
            torch.where(
                x < 0.5, torch.full_like(x, value_l), torch.full_like(x, value_r)
            )
            for value_l, value_r in (
                (q["rhoL"], q["rhoR"]),
                (q["rhoL"] * q["uL"], q["rhoR"] * q["uR"]),
                (
                    q["pL"] / (GAMMA - 1.0) + 0.5 * q["rhoL"] * q["uL"] ** 2,
                    q["pR"] / (GAMMA - 1.0) + 0.5 * q["rhoR"] * q["uR"] ** 2,
                ),
            )
        ]
    )
    # The fluxes through the ends of the domain change the totals only if a wave is there.
    flux = torch.stack(
        (
            rho * u,
            rho * u**2 + p,
            u * (p / (GAMMA - 1.0) + 0.5 * rho * u**2 + p),
        )
    )
    change = torch.trapezoid(conserved - initial, x)
    through_ends = t * (flux[:, 0] - flux[:, -1])
    scale = torch.trapezoid(conserved.abs(), x)
    torch.testing.assert_close(
        change, through_ends, rtol=0, atol=1e-4 * float(scale.max())
    )


@pytest.mark.parametrize("name", PROBLEMS)
def test_mirroring_the_problem_mirrors_the_solution(name: str):
    q = PROBLEMS[name]
    mirrored = dict(
        rhoL=q["rhoR"], uL=-q["uR"], pL=q["pR"], rhoR=q["rhoL"], uR=-q["uL"], pR=q["pL"]
    )
    x = torch.linspace(-1.0, 2.0, 1001, dtype=torch.float64)
    t = TIMES.get(name, 0.15)
    a, b = solved(q, x, t), solved(mirrored, 1.0 - x, t)
    for field, sign in (("density", 1.0), ("velocity", -1.0), ("pressure", 1.0)):
        torch.testing.assert_close(a[field], sign * b[field], rtol=1e-10, atol=1e-10)


def test_a_cell_does_not_depend_on_the_others_asked_for():
    """Another cell moves a result by the rounding of the vector math alone: its width
    sets whether a lane or the scalar tail computes a cell, which is a few ulps."""
    x = torch.linspace(-1.0, 2.0, 301, dtype=torch.float64)
    whole = solved(PROBLEMS["sod"], x, t=0.2)
    part = solved(PROBLEMS["sod"], x[100:140], t=0.2)
    for field in ("density", "velocity", "pressure"):
        torch.testing.assert_close(
            whole[field][100:140],
            part[field],
            rtol=16 * torch.finfo(torch.float64).eps,
            atol=0.0,
        )


def test_a_state_without_density_or_pressure_is_refused():
    x = torch.linspace(0.0, 1.0, 8, dtype=torch.float64)
    with pytest.raises(ValueError, match="positive density and pressure"):
        solved({**PROBLEMS["sod"], "rhoR": 0.0}, x, t=0.1)


def test_no_time_has_no_solution():
    x = torch.linspace(0.0, 1.0, 8, dtype=torch.float64)
    assert exact_riemann(**PROBLEMS["sod"], gamma=GAMMA, x=x, x0=0.5, t=0.0) is None


def test_the_temperature_is_the_pressure_over_the_gas_constant_times_the_density():
    x = torch.linspace(0.0, 1.0, 64, dtype=torch.float64)
    problem = {"rhoL": 1.0, "uL": 0.0, "pL": 1.0, "rhoR": 0.125, "uR": 0.0, "pR": 0.1}
    unit = exact_riemann(**problem, gamma=1.4, x=x, x0=0.5, t=0.2)
    heavy = exact_riemann(**problem, gamma=1.4, x=x, x0=0.5, t=0.2, gas_constant=2.5)
    assert unit is not None and heavy is not None
    torch.testing.assert_close(
        unit["temperature"], unit["pressure"] / unit["density"], rtol=1e-12, atol=0
    )
    torch.testing.assert_close(
        heavy["temperature"],
        heavy["pressure"] / (2.5 * heavy["density"]),
        rtol=1e-12,
        atol=0,
    )
    torch.testing.assert_close(heavy["density"], unit["density"])


def _problems(count: int) -> dict[str, torch.Tensor]:
    """Random states, vacuum cases among them, as one tensor of each state."""
    generator = torch.Generator().manual_seed(11)

    def draw(low: float, high: float) -> torch.Tensor:
        span = torch.rand(count, generator=generator, dtype=torch.float64)
        return low + (high - low) * span

    return {
        "rhoL": draw(-3.0, 3.0).exp(),
        "rhoR": draw(-3.0, 3.0).exp(),
        "pL": draw(-4.0, 3.0).exp(),
        "pR": draw(-4.0, 3.0).exp(),
        "uL": draw(-3.0, 3.0),
        "uR": draw(-3.0, 3.0),
        "gamma": draw(1.1, 2.0),
    }


def test_a_batch_of_problems_is_the_problems_solved_one_by_one():
    """
    One call over a tensor of problems, each with its own position, gives what a call
    for each problem gives.

    The batch holds vacuum problems and others.
    """
    problems = _problems(200)
    ray = torch.linspace(-1.5, 1.5, 200, dtype=torch.float64)
    batch = exact_riemann(**problems, x=ray, x0=0.0, t=1.0)
    assert batch is not None

    for index in range(0, 200, 7):
        single = exact_riemann(
            **{key: float(value[index]) for key, value in problems.items()},
            x=ray[index : index + 1],
            x0=0.0,
            t=1.0,
        )
        assert single is not None
        for name in ("density", "velocity", "pressure", "temperature"):
            torch.testing.assert_close(
                batch[name][index : index + 1], single[name], rtol=1e-13, atol=1e-13
            )
    assert (batch["density"] == 0.0).any()
    assert (batch["density"] > 0.0).any()


def test_a_batch_runs_in_the_dtype_of_the_positions():
    problems = {key: value.float() for key, value in _problems(50).items()}
    ray = torch.linspace(-1.0, 1.0, 50)
    out = exact_riemann(**problems, x=ray, x0=0.0, t=1.0)
    assert out is not None
    assert out["density"].dtype == torch.float32
    assert torch.isfinite(out["pressure"]).all()
