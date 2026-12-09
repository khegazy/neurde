# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
``solver.shifted_populations``: the mass population stored as ``f - w``
(`neurde.physics_schemes.common.capabilities.ShiftedPopulations`).

It is a storage change, not a physics one: in double precision a shifted run is the full run
to roundoff, the files record the whole populations, and a run that would read the absolute
population is refused at build.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import h5py
import pytest
import torch
from neurde.equilibrium_closures.numeric.polynomial import (
    compute_isothermal_polynomial_equilibrium,
)
from neurde.simulation.access import kinetic_solver_of
from tests.support.cases import compose_case
from tests.support.physics import lattice
from tests.support.rollout_files import written_rollout
from tests.support.solvers import (
    build_solver,
    flow_literal,
    rollout_from_case_initialize,
)

CASE = "testing/minimal_weakly"
STEPS = 20
SHIFT = "++case.solver.shifted_populations=true"


def weakly(collision: str = "bgk", *extra: str, shifted: bool = False) -> list[str]:
    """The weakly compressible box on a collision that reads no stability scale, in the
    polynomial equilibrium, over a small grid."""
    return [
        f"collision@case.collision={collision}",
        "++case.equilibrium_closure.F=polynomial",
        "++case.collision.stabilizer=null",
        "++case.discretization.spatial.grid=[16,16]",
        f"++case.discretization.temporal.grid={STEPS}",
        *extra,
        *([SHIFT] if shifted else []),
    ]


def observables_after(overrides: Sequence[str]) -> dict[str, torch.Tensor]:
    run_cfg = compose_case(CASE, overrides)
    solver, discretization = build_solver(run_cfg)
    return rollout_from_case_initialize(solver, run_cfg, discretization, steps=STEPS)[1]


@pytest.mark.parametrize(
    "collision", ["bgk", "mrt", "regularized", "recursive_regularized"]
)
def test_a_shifted_run_is_the_full_run_to_roundoff(collision: str) -> None:
    full = observables_after(weakly(collision))
    shifted = observables_after(weakly(collision, shifted=True))

    for name in ("density", "velocity", "pressure"):
        torch.testing.assert_close(shifted[name], full[name], rtol=0.0, atol=1e-13)


def test_a_shifted_run_with_a_convective_outflow_is_the_full_run() -> None:
    """A zero-gradient face and a convective outflow, which rebuilds its populations
    from the equilibrium, shifted or whole."""
    faces = {"low": {"type": "neuman"}, "high": {"type": "convective_outflow"}}
    open_x = (
        "++case.boundary_conditions.Periodic.axes=[y]",
        f"++case.boundary_conditions.x={flow_literal(faces)}",
    )
    full = observables_after(weakly("bgk", *open_x))
    shifted = observables_after(weakly("bgk", *open_x, shifted=True))

    torch.testing.assert_close(
        shifted["velocity"], full["velocity"], rtol=0.0, atol=1e-13
    )
    assert full["velocity"].abs().max() > 1e-3


def test_a_shifted_run_with_a_body_force_is_the_full_run() -> None:
    """Guo's source is added to the collided populations, whole or shifted."""
    force = ("+forcing@case.physics.forcing_term=constant",)
    full = observables_after(weakly("bgk", *force))
    shifted = observables_after(weakly("bgk", *force, shifted=True))

    torch.testing.assert_close(
        shifted["velocity"], full["velocity"], rtol=0.0, atol=1e-13
    )
    assert full["velocity"].abs().max() > 1e-6


def test_the_shifted_equilibrium_is_the_full_one_less_the_rest() -> None:
    d2q9 = lattice("D2Q9")
    generator = torch.Generator().manual_seed(0)
    density = 1.0 + 1e-3 * torch.rand(1, 1, 5, 5, generator=generator).double()
    velocity = 1e-2 * torch.randn(1, 2, 5, 5, generator=generator).double()
    theta = torch.full_like(density, 1.0 / 3.0)
    rest = d2q9.static_weights.double().view(1, 9, 1, 1)

    full = compute_isothermal_polynomial_equilibrium(
        d2q9, torch.float64, density, velocity, theta
    )
    shifted = compute_isothermal_polynomial_equilibrium(
        d2q9, torch.float64, density, velocity, theta, rest=rest
    )

    torch.testing.assert_close(shifted, full - rest, rtol=0.0, atol=1e-15)
    assert shifted.abs().max() < rest.min()


def test_the_density_of_shifted_populations_is_one_plus_their_sum() -> None:
    run_cfg = compose_case(CASE, weakly(shifted=True))
    physics = kinetic_solver_of(build_solver(run_cfg)[0]).physics
    generator = torch.Generator().manual_seed(1)
    departure = 1e-4 * torch.randn(1, 9, 4, 4, generator=generator).double()

    moments = physics.moments({"F": departure})

    torch.testing.assert_close(
        moments["density"], 1.0 + departure.sum(dim=1, keepdim=True)
    )
    velocities = physics.lattice.velocities.to(departure)
    torch.testing.assert_close(
        moments["momentum_density"],
        torch.einsum("bq...,qd->bd...", departure, velocities),
    )


def test_a_rollout_file_holds_the_whole_populations(tmp_path: Path) -> None:
    paths = {
        shifted: written_rollout(
            CASE,
            *weakly(shifted=shifted),
            tmp_path=tmp_path / str(shifted),
            steps=5,
            io={"record_equilibria": True},
        )
        for shifted in (False, True)
    }

    with h5py.File(paths[False]) as full, h5py.File(paths[True]) as shifted:
        for name in ("F", "Feq"):
            whole = shifted[f"mesoscopic/dists/{name}"][()]
            assert whole.dtype == full[f"mesoscopic/dists/{name}"].dtype
            torch.testing.assert_close(
                torch.tensor(whole),
                torch.tensor(full[f"mesoscopic/dists/{name}"][()]),
                rtol=0.0,
                atol=1e-13,
            )
        assert shifted["mesoscopic/dists/F"][()].min() > 0.0


def forecast_dists(overrides: Sequence[str]) -> dict[str, torch.Tensor]:
    run_cfg = compose_case(CASE, overrides)
    solver, discretization = build_solver(run_cfg)
    return rollout_from_case_initialize(solver, run_cfg, discretization, steps=STEPS)[0]


def test_an_in_memory_forecast_holds_the_whole_populations() -> None:
    """The forecast returns the populations that a rollout file holds, shifted run or
    not, in the precision that the run stored them in."""
    full = forecast_dists(weakly())
    shifted = forecast_dists(weakly(shifted=True))

    assert shifted.keys() == full.keys()
    for name, whole in shifted.items():
        assert whole.dtype == full[name].dtype
        torch.testing.assert_close(whole, full[name], rtol=0.0, atol=1e-13)
    assert shifted["F"].min() > 0.0


@pytest.mark.parametrize(
    ("overrides", "why"),
    [
        (
            [
                "collision@case.collision=entropic_bgk",
                "++case.equilibrium_closure.F=polynomial",
                "++case.collision.stabilizer=null",
                "++case.collision.stabilizer={type: entropic, max_iterations: 50, input_dists: [F, Feq]}",
            ],
            "logarithm",
        ),
        (
            [*weakly("bgk")[:1], "++case.collision.stabilizer=null"],
            "not the polynomial one",
        ),
        (
            weakly("bgk", "+subgrid/eddy@case.subgrid.eddy=smagorinsky"),
            "eddy closure",
        ),
    ],
    ids=["entropic collision", "entropic equilibrium", "eddy closure"],
)
def test_a_run_that_reads_the_absolute_population_is_refused(
    overrides: list[str], why: str
) -> None:
    run_cfg = compose_case(CASE, [*overrides, SHIFT])

    with pytest.raises(ValueError, match=why):
        build_solver(run_cfg)


def test_a_physics_that_cannot_store_shifted_populations_is_refused() -> None:
    run_cfg = compose_case("testing/minimal_compressible", [SHIFT])

    with pytest.raises(ValueError, match="cannot store its populations shifted"):
        build_solver(run_cfg)
