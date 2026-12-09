# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/lbm/subgrid/eddy/smagorinsky.py`: the Smagorinsky closure of the LBM.

Oracles that do not share the code: the relaxation time that a stress built from a known
strain implies (the closed form is the inverse of ``a = -2 rho theta tau_eff S``), the
filtered Navier-Stokes equation for a shear wave integrated on a fine grid (what the
closure is a closure of, [@Malaspinas2012, Sec. 5.2]), and the delivery of a
population source through the raised relaxation time.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from neurde.config.components.subgrid import EddyConfig
from neurde.context.identity import Identity
from neurde.lattice import Lattice
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.solver import LBMSolver
from neurde.solver.lbm.subgrid.eddy import get_eddy_closure
from neurde.solver.lbm.subgrid.eddy.smagorinsky import Smagorinsky
from pydantic import ValidationError
from tests.support.cases import compose_case
from tests.support.contexts import CPU64
from tests.support.fields import lattice_carrier
from tests.support.physics import lattice
from tests.support.solvers import (
    fresh_solver_for,
    rollout_populations_and_observables,
)

SPATIAL = (5, 4, 3)
CONSTANT = 0.4


def closure(owner: Lattice, constant: float = CONSTANT) -> Smagorinsky:
    config = EddyConfig(type="smagorinsky", constant=constant)
    model = get_eddy_closure(config, CPU64, owner)
    assert isinstance(model, Smagorinsky)
    return model


def stressed_populations(
    owner: Lattice, strain: torch.Tensor, density: torch.Tensor, tau_eff: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(F, Feq)`` whose departure holds the stress ``a = -2 rho theta tau_eff S``: the
    equilibrium at rest and the departure the Hermite expansion of that stress is."""
    nodes = torch.tensor(owner.spec.nodes, dtype=torch.float64)
    theta = owner.reference_temperature
    identity = torch.eye(owner.D, dtype=torch.float64)
    stress = -2 * theta * (density * tau_eff).unsqueeze(1) * strain
    hermite_2 = nodes[:, :, None] * nodes[:, None, :] - theta * identity
    projected = torch.einsum("zab...,qab->zq...", stress, hermite_2) / (2 * theta**2)
    weights = owner.static_weights.view(1, -1, *([1] * (projected.ndim - 2)))
    feq = weights * density
    return feq + weights * projected, feq


def random_strain(owner: Lattice, spatial: tuple[int, ...], seed: int) -> torch.Tensor:
    """``(B, D, D, *spatial)``: a symmetric strain that differs from cell to cell."""
    generator = torch.Generator().manual_seed(seed)
    raw = 0.05 * torch.randn(
        2, owner.D, owner.D, *spatial, generator=generator, dtype=torch.float64
    )
    return 0.5 * (raw + raw.transpose(1, 2))


@pytest.mark.parametrize("name", ["D2Q9", "D3Q27"])
def test_the_time_scale_is_the_one_the_stress_was_built_from(name: str) -> None:
    """``tau_eff = tau + sqrt(2) C^2 |S|_F / theta``: a departure holding the stress of
    a known strain at that time gives it back, whatever the strain, the density and
    ``tau``."""
    owner = lattice(name)
    spatial = SPATIAL[: owner.D]
    generator = torch.Generator().manual_seed(1)
    strain = random_strain(owner, spatial, seed=2)
    density = 0.9 + 0.2 * torch.rand(
        (2, 1, *spatial), generator=generator, dtype=torch.float64
    )
    tau = 0.52 + torch.rand((2, 1, *spatial), generator=generator, dtype=torch.float64)
    norm = strain.flatten(1, 2).pow(2).sum(1, keepdim=True).sqrt()
    tau_eff = tau + math.sqrt(2) * CONSTANT**2 * norm / owner.reference_temperature
    # A mass the populations hold off equilibrium (a source's half step) is no strain:
    # ``F`` holds ``density + mass``, its equilibrium ``density``.
    mass = 0.01 * torch.rand((2, 1, *spatial), generator=generator, dtype=torch.float64)
    F, feq = stressed_populations(owner, strain, density + mass, tau_eff)
    feq = feq - owner.static_weights.view(1, -1, *([1] * owner.D)) * mass
    fields = lattice_carrier({}, {"F": F, "Feq": feq})

    got = closure(owner)(fields, dist_label="F", time_scale=tau)

    torch.testing.assert_close(got, tau_eff, rtol=1e-12, atol=1e-13)
    torch.testing.assert_close(
        fields.mesoscopic["subgrid_time_scale"], tau_eff - tau, rtol=1e-9, atol=1e-13
    )


def test_without_a_constant_the_time_scale_is_the_physics() -> None:
    owner = lattice("D2Q9")
    spatial = SPATIAL[:2]
    strain = random_strain(owner, spatial, seed=3)
    density = torch.ones((2, 1, *spatial), dtype=torch.float64)
    tau = torch.full((2, 1, *spatial), 0.6, dtype=torch.float64)
    F, feq = stressed_populations(owner, strain, density, tau)
    fields = lattice_carrier({}, {"F": F, "Feq": feq})

    got = closure(owner, constant=1e-9)(fields, dist_label="F", time_scale=tau)

    torch.testing.assert_close(got, tau, rtol=1e-12, atol=0)


def test_populations_at_equilibrium_have_no_eddy_viscosity() -> None:
    owner = lattice("D2Q9")
    shape = (2, owner.Q, *SPATIAL[:2])
    weights = owner.static_weights.view(1, -1, 1, 1)
    feq = weights * torch.ones(shape, dtype=torch.float64)
    fields = lattice_carrier({}, {"F": feq.clone(), "Feq": feq})
    tau = torch.full((2, 1, *SPATIAL[:2]), 0.7, dtype=torch.float64)

    got = closure(owner)(fields, dist_label="F", time_scale=tau)

    torch.testing.assert_close(got, tau)
    assert float(fields.mesoscopic["subgrid_time_scale"].abs().max()) == 0.0


def test_a_scalar_time_scale_becomes_one_per_cell() -> None:
    owner = lattice("D2Q9")
    spatial = SPATIAL[:2]
    strain = random_strain(owner, spatial, seed=4)
    density = torch.ones((2, 1, *spatial), dtype=torch.float64)
    F, feq = stressed_populations(owner, strain, density, torch.full_like(density, 0.7))

    got = closure(owner)(
        lattice_carrier({}, {"F": F, "Feq": feq}),
        dist_label="F",
        time_scale=torch.tensor(0.7, dtype=torch.float64),
    )

    assert got.shape == (2, 1, *spatial)
    assert float(got.max()) > float(got.min()) > 0.7


# ---- config --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fields",
    [
        {"type": "smagorinsky", "constant": 0.0},
        {"type": "smagorinsky", "constant": -0.1},
        {"type": "smagorinsky"},
        {"type": "sigma", "constant": 0.0},
    ],
)
def test_the_config_refuses_a_closure_without_a_positive_constant(
    fields: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        EddyConfig.model_validate(fields)


@pytest.mark.parametrize(
    "case",
    [
        "testing/minimal_compressible",
        "testing/minimal_swe",
        "testing/minimal_mhd",
    ],
)
def test_a_physics_that_is_not_one_isothermal_population_refuses_the_closure(
    case: str,
) -> None:
    """
    The closure needs one isothermal population [@Malaspinas2012, Sec. 5.3].

    With more than the stress to filter, one modified relaxation time is not the
    closure.
    """
    with pytest.raises(ValueError, match="single isothermal population"):
        fresh_solver_for(case, "+subgrid/eddy@case.subgrid.eddy=smagorinsky")


# ---- identity ------------------------------------------------------------------------


def test_a_closure_and_its_constant_move_the_identity_key() -> None:
    def key(*overrides: str) -> str:
        return Identity.from_run(compose_case("testing/minimal_weakly", overrides)).key

    plain = key()
    closed = key("+subgrid/eddy@case.subgrid.eddy=smagorinsky")
    stronger = key(
        "+subgrid/eddy@case.subgrid.eddy=smagorinsky",
        "++case.subgrid.eddy.constant=0.2",
    )

    assert len({plain, closed, stronger}) == 3


# ---- through the solver --------------------------------------------------------------

N = 32
STEPS = 400
AMPLITUDE = 0.08
REYNOLDS = 400


def shear_wave_amplitudes(*overrides: str) -> tuple[float, float, float]:
    """The projection of the velocity on the initial wave at the start and at the end of
    a decaying shear wave through the solver, and the lattice viscosity."""
    solver = fresh_solver_for(
        "testing/minimal_weakly",
        f"case.discretization.spatial.grid=[{N},{N}]",
        f"case.discretization.temporal.grid={STEPS}",
        f"++case.physics.parameters.reynolds={REYNOLDS}",
        "++case.collision.stabilizer=null",
        "collision@case.collision=bgk",
        *overrides,
    )
    solver = kinetic_solver_of(solver)
    y = torch.arange(N, dtype=torch.float64) / N
    wave = torch.sin(2 * math.pi * y)
    velocity = torch.zeros(1, 2, N, N, dtype=torch.float64)
    velocity[:, 0] = AMPLITUDE * wave
    density = torch.ones(1, 1, N, N, dtype=torch.float64)
    _, recorded = rollout_populations_and_observables(
        solver,
        {
            "density": density,
            "velocity": velocity,
            "temperature": torch.full_like(
                density, solver.lattice.reference_temperature
            ),
        },
        steps=STEPS,
        equilibrium_start=True,
    )
    amplitude = 2 * (recorded["velocity"][0, 0] * wave).mean(dim=(-1, -2))
    viscosity = solver.physics.kinematic_viscosity_lattice
    assert viscosity is not None
    return float(amplitude[0]), float(amplitude[-1]), float(viscosity)


def filtered_shear_wave_decay(nu: float, constant: float) -> float:
    """
    ``d_t u = d_y ((nu + C^2 |d_y u|) d_y u)`` on a periodic line, fine grid, RK4:

    the amplitude of ``sin(2 pi y / N)`` at the time ``STEPS`` over its value at the
    time 1 (the first step the solver records).
    """
    points = 256
    dy = N / points
    y = torch.arange(points, dtype=torch.float64) * dy
    wave = torch.sin(2 * math.pi * y / N)
    u = AMPLITUDE * wave

    def rhs(v: torch.Tensor) -> torch.Tensor:
        gradient = (torch.roll(v, -1) - v) / dy  # at the half points
        flux = (nu + constant**2 * gradient.abs()) * gradient
        return (flux - torch.roll(flux, 1)) / dy

    def advance(v: torch.Tensor, time: float) -> torch.Tensor:
        dt = 0.25
        for _ in range(round(time / dt)):
            k1 = rhs(v)
            k2 = rhs(v + 0.5 * dt * k1)
            k3 = rhs(v + 0.5 * dt * k2)
            k4 = rhs(v + dt * k3)
            v = v + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return v

    first = advance(u, 1.0)
    last = advance(first, STEPS - 1.0)
    return float((last * wave).mean() / (first * wave).mean())


def test_a_shear_wave_decays_as_the_filtered_equation_says() -> None:
    """
    The consistent closure follows the filtered equation [@Malaspinas2012, Sec. 5.2].

    The LBM with the
    raised relaxation time follows ``d_t u = d_y ((nu + (C dx)^2 |S|) d_y u)``, for a
    shear flow ``|S| = |d_y u|``, and the same wave without it follows the viscosity
    alone, which is a different decay.
    """
    start, closed_end, nu = shear_wave_amplitudes(
        "+subgrid/eddy@case.subgrid.eddy=smagorinsky",
        f"++case.subgrid.eddy.constant={CONSTANT}",
    )
    _, open_end, _ = shear_wave_amplitudes()

    closed = filtered_shear_wave_decay(nu, CONSTANT)
    open_ = filtered_shear_wave_decay(nu, 0.0)

    # The viscosity alone is the lattice's own 0.3 % (the discrete wavenumber, BGK's);
    # what the closure adds to it is the equation's to 0.1 %.
    assert open_end / start == pytest.approx(open_, abs=4e-3)
    assert closed_end / open_end == pytest.approx(closed / open_, abs=1e-3)
    assert open_ - closed > 0.02  # the closure is a different, larger decay


# ---- with every collision, and a force -------------------------------------------------


@pytest.mark.parametrize(
    "collision", ["bgk", "regularized", "recursive_regularized", "mrt"]
)
def test_every_collision_carries_the_closure(collision: str) -> None:
    solver = fresh_solver_for(
        "testing/minimal_weakly",
        f"case.discretization.spatial.grid=[{N},{N}]",
        "case.discretization.temporal.grid=60",
        "++case.collision.stabilizer=null",
        f"collision@case.collision={collision}",
        "+subgrid/eddy@case.subgrid.eddy=smagorinsky",
    )
    solver = kinetic_solver_of(solver)
    y = torch.arange(N, dtype=torch.float64) / N
    velocity = torch.zeros(1, 2, N, N, dtype=torch.float64)
    velocity[:, 0] = AMPLITUDE * torch.sin(2 * math.pi * y)
    density = torch.ones(1, 1, N, N, dtype=torch.float64)

    _, recorded = rollout_populations_and_observables(
        solver,
        {
            "density": density,
            "velocity": velocity,
            "temperature": torch.full_like(
                density, solver.lattice.reference_temperature
            ),
        },
        steps=60,
        equilibrium_start=True,
    )

    assert solver.rollout_stats.accepted_steps == 60
    assert float(recorded["subgrid_time_scale"].max()) > 0.0
    assert torch.isfinite(recorded["velocity"]).all()


def test_the_closure_keeps_the_delivery_of_a_population_source() -> None:
    """A source built for the physics' time reads the one the collision applied
    (`BaseCollision.time_scale`), the raised one: delivered mass and momentum are the
    source's, cell by cell."""
    from tests.support.solvers import solver_default_dtype

    grid = 8
    solver = fresh_solver_for(
        "testing/minimal_weakly",
        f"case.discretization.spatial.grid=[{grid},{grid}]",
        "collision@case.collision=bgk",
        "++case.collision.stabilizer=null",
        "+subgrid/eddy@case.subgrid.eddy=smagorinsky",
        "++case.subgrid.eddy.constant=0.5",
    )
    solver = kinetic_solver_of(solver)
    assert isinstance(solver, LBMSolver)
    physics, collide = solver.physics, solver.collision
    assert physics is not None and collide is not None
    generator = torch.Generator().manual_seed(2)
    shape = (1, 1, grid, grid)
    dtype = torch.float64
    q = 1e-3 * torch.randn(shape, generator=generator, dtype=dtype)
    force = 1e-3 * torch.randn((1, 2, grid, grid), generator=generator, dtype=dtype)

    with torch.no_grad(), solver_default_dtype(solver):
        fields = solver.make_fields(
            observables={
                "density": 1.0
                + 0.05 * torch.randn(shape, generator=generator, dtype=dtype),
                "velocity": 0.05
                * torch.randn((1, 2, grid, grid), generator=generator, dtype=dtype),
                "temperature": torch.full(shape, 1.0 / 3.0, dtype=dtype),
            },
            units="lattice",
        )
        fields = solver.seed_populations_from_observables(fields)
        populations = fields.dists["F"]
        fields.dists["F"] = populations * (
            1.0
            + 0.4
            * (
                2.0 * torch.rand(populations.shape, generator=generator, dtype=dtype)
                - 1.0
            )
        )
        before = fields.dists["F"].clone()
        fields.forcing["q"] = q
        fields.forcing["F_src"] = force
        physics.finalize_step_observables(fields)
        fields = solver.compute_equilibrium_populations(fields)
        solver.collide(fields)
        rate = collide.time_scale(fields)
        after = fields.dists["F_collided"]
        velocity = fields.observables["velocity"]

    assert float(fields.mesoscopic["subgrid_time_scale"].max()) > 1e-3
    assert float((rate - physics.get_collision_time_scale()).abs().max()) > 1e-3
    c = solver.lattice.velocities.to(dtype)
    torch.testing.assert_close(
        (after - before).sum(dim=1, keepdim=True), q, rtol=1e-10, atol=1e-13
    )
    torch.testing.assert_close(
        torch.einsum("bq...,qd->bd...", after - before, c),
        force + q * velocity,
        rtol=1e-10,
        atol=1e-13,
    )
