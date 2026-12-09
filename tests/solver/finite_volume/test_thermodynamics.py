# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Equilibria, pressure and conserved-moment recovery of a built finite-volume solver
(`neurde/solver/finite_volume/populations/kinetics.py`)."""

from __future__ import annotations

import pytest
import torch
from hypothesis import given
from neurde.kinetic.contracts import GradPopulationContract
from tests.support import strategies as st_k
from tests.support.assertions import ATOL, RTOL
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import build_finite_volume, fresh_solver_for, solver_for

RAW_SOD = "testing/finite_volume_raw_sod"
SMALL_SOD = "case.discretization.spatial.grid=[16]"


# --------------------------------------------------------------------------- #
# Equilibria
# --------------------------------------------------------------------------- #


def test_the_cell_equilibria_hold_the_density_and_the_internal_energy() -> None:
    """``sum f_eq = rho`` and ``sum g_eq = (Cv - D/2) T rho`` (paper Eqs. 10-11), at any
    temperature of the cell."""
    run_cfg = compose_case("sod/default", [SMALL_SOD])
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    fields = initial_fields(run_cfg, solver)
    rho = fields.observables["density"]
    temperature = fields.observables["temperature"]
    lattice_g = solver.kinetics.lattice_for(GradPopulationContract.G)

    fields = solver.compute_equilibrium_populations(fields)

    torch.testing.assert_close(
        fields.dists["feq"].sum(dim=1, keepdim=True), rho, rtol=RTOL, atol=ATOL
    )
    torch.testing.assert_close(
        fields.dists["geq"].sum(dim=1, keepdim=True),
        (solver.kinetics.Cv - lattice_g.D / 2.0) * temperature * rho,
        rtol=RTOL,
        atol=ATOL,
    )


DUAL_LATTICE = (
    "++case.physics.population_lattices.g.type=D2Q9",
    "++case.physics.population_lattices.g.shifts=[0.0,0.0]",
    "++case.physics.population_lattices.g.use_static_weights=true",
)


@pytest.mark.parametrize(
    "overrides", [(), DUAL_LATTICE], ids=("one-lattice", "g-on-D2Q9")
)
def test_the_equilibria_sum_to_the_observables_the_model_declares(
    overrides: tuple[str, ...],
) -> None:
    """Whatever lattice ``g`` lives on, the model's own sums of the equilibria at
    ``(rho, u, T)`` are the density, the momentum and the energy ``C_v rho T + rho u^2 /
    2`` (the nontranslational split: ``sum |v|^2 f / 2`` takes the translation, ``sum
    g`` the rest)."""
    solver = finite_volume_solver(solver_for(RAW_SOD, SMALL_SOD, *overrides))
    generator = torch.Generator().manual_seed(2)
    rho = 0.5 + torch.rand(1, 1, 16, generator=generator, dtype=torch.float64)
    T = 0.5 + torch.rand(1, 1, 16, generator=generator, dtype=torch.float64)
    u = torch.zeros(1, 2, 16, dtype=torch.float64)
    u[:, 0] = 0.3 * torch.randn(1, 16, generator=generator, dtype=torch.float64)

    equilibria = solver.kinetics.equilibrium_populations(
        {"density": rho, "velocity": u, "temperature": T}
    )

    lattice_f, lattice_g = (
        solver.kinetics.lattice_for(GradPopulationContract.F),
        solver.kinetics.lattice_for(GradPopulationContract.G),
    )
    assert equilibria["ft"].shape[1] == lattice_f.Q
    assert equilibria["gt"].shape[1] == lattice_g.Q
    torch.testing.assert_close(
        equilibria["gt"].sum(dim=1, keepdim=True),
        (solver.kinetics.Cv - lattice_g.D / 2.0) * rho * T,
        rtol=1e-12,
        atol=0.0,
    )
    nodes = solver.kinetics.population_velocities(u, T)
    moments = {m.name: m for m in solver.physics.populations.moments}
    torch.testing.assert_close(
        moments["density"].evaluate(equilibria, nodes), rho, rtol=1e-12, atol=0.0
    )
    torch.testing.assert_close(
        moments["momentum_density"].evaluate(equilibria, nodes),
        rho * u,
        rtol=1e-12,
        atol=1e-14,
    )
    torch.testing.assert_close(
        moments["energy_density"].evaluate(equilibria, nodes),
        solver.kinetics.Cv * rho * T + 0.5 * rho * (u * u).sum(dim=1, keepdim=True),
        rtol=1e-12,
        atol=0.0,
    )


def test_a_collide_recomputes_the_equilibria_when_the_observables_moved_since_the_stamp() -> (
    None
):
    """A CFL rejection restores the observables while the cached equilibria are
    stale."""
    run_cfg = compose_case("sod/default", [SMALL_SOD])
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    fields = initial_fields(run_cfg, solver)
    solver.collision.viscous_time(fields, 1.0)
    fields = solver.compute_equilibrium_populations(fields)
    stale_feq = fields.dists["feq"]
    fields.observables["density"] = fields.observables["density"] * 1.01

    equilibria = solver.kinetics.cell_equilibria_for_collide(fields)

    feq = equilibria["ft"]
    assert feq is not stale_feq
    assert not torch.equal(feq, stale_feq)
    torch.testing.assert_close(
        feq, solver.kinetics.equilibrium_populations(fields.observables)["ft"]
    )
    assert equilibria["gt"] is not fields.dists["geq"]


# --------------------------------------------------------------------------- #
# Pressure and moment recovery
# --------------------------------------------------------------------------- #


def test_the_pressure_is_the_ideal_gas_law() -> None:
    run_cfg = compose_case("sod/default", [SMALL_SOD])
    solver = fresh_solver_for("sod/default", SMALL_SOD)
    solver = finite_volume_solver(solver)
    observables = initial_fields(run_cfg, solver).observables

    solver.kinetics.pressure(observables)

    r_specific = float(solver.physics.physics_parameters.R_specific)
    torch.testing.assert_close(
        observables["pressure"],
        observables["density"] * observables["temperature"] * r_specific,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.property
@given(
    f=st_k.positive_tensor((1, 5, 2, 3, 4), low=0.2, high=2.0),
    g=st_k.positive_tensor((1, 5, 2, 3, 4), low=0.5, high=2.0),
    velocities=st_k.signed_tensor((1, 5, 3, 2, 3, 4), bound=0.9),
)
def test_the_observables_of_populations_follow_from_their_moments_for_any_rank_and_velocity_dim(
    f: torch.Tensor, g: torch.Tensor, velocities: torch.Tensor
) -> None:
    """Density is ``sum f``, velocity ``sum f c / rho`` and temperature the energy left
    after the bulk kinetic energy over ``Cv``, for 3 spatial axes and 3 velocity
    components."""
    solver = finite_volume_solver(solver_for(RAW_SOD))
    floor = float(solver.numeric.floor)

    observables = solver.kinetics.observables_from_populations(
        solver.kinetics.by_label(f, g), velocities
    )
    rho, u, T = (
        observables["density"],
        observables["velocity"],
        observables["temperature"],
    )

    rho_expected = f.sum(dim=1, keepdim=True)
    momentum = (f.unsqueeze(2) * velocities).sum(dim=1)
    energy = (f * 0.5 * (velocities * velocities).sum(dim=2) + g).sum(
        dim=1, keepdim=True
    )
    rho_safe = rho_expected.clamp(min=floor)
    u_expected = momentum / rho_safe
    T_expected = (
        (energy / rho_safe - 0.5 * (u_expected * u_expected).sum(dim=1, keepdim=True))
        / solver.kinetics.Cv
    ).clamp(min=floor)
    torch.testing.assert_close(rho, rho_expected, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(u, u_expected, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(T, T_expected, rtol=RTOL, atol=ATOL)


def _starved_energy_state(
    solver, *, density: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Five nodes all moving at ``u = 3`` along the first axis, and an internal-energy.

    population negative enough that the energy leaves no positive temperature: the failed
    split. Per mass the energy is ``4.5 - 0.5 = 4`` and the kinetic part ``4.5``.
    """
    shape = (1, 5, 1, 1, 1)
    f = torch.full(shape, density / 5, dtype=torch.float64)
    g = torch.full(shape, -0.5 * density / 5, dtype=torch.float64)
    velocities = torch.zeros(1, 5, 3, 1, 1, 1, dtype=torch.float64)
    velocities[:, :, 0] = 3.0
    return f, g, velocities


@pytest.mark.parametrize("density", [1.0, 100.0], ids=("contact-scale", "shocked"))
def test_a_cell_whose_energy_leaves_no_temperature_keeps_its_moments_and_is_floored(
    density: float,
) -> None:
    """The moments stand as they are at any density; the temperature, which the energy
    leaves negative, is the floor, and the time-stepping policy refuses that frame."""
    solver = finite_volume_solver(solver_for(RAW_SOD))
    f, g, velocities = _starved_energy_state(solver, density=density)

    observables = solver.kinetics.observables_from_populations(
        solver.kinetics.by_label(f, g), velocities
    )
    rho, u, T = (
        observables["density"],
        observables["velocity"],
        observables["temperature"],
    )

    assert float(rho) == pytest.approx(density)
    assert float(u[0, 0]) == pytest.approx(3.0)
    assert float(T) == float(solver.numeric.floor)


@pytest.mark.property
@given(
    f=st_k.signed_tensor((1, 16, 8), bound=3.0),
    g=st_k.signed_tensor((1, 9, 8), bound=3.0),
    velocities=st_k.signed_tensor((1, 16, 2, 8), bound=1.0),
)
def test_the_energy_is_the_kinetic_sum_of_f_plus_the_internal_populations_of_g_on_its_own_stencil(
    f: torch.Tensor, g: torch.Tensor, velocities: torch.Tensor
) -> None:
    """``E = sum f |v|^2 / 2 + sum g``, with ``g`` on fewer nodes than ``f``."""
    solver = finite_volume_solver(solver_for(RAW_SOD))

    declared = {m.name: m for m in solver.physics.populations.moments}
    energy = declared["energy_density"].evaluate({"ft": f, "gt": g}, {"ft": velocities})

    expected = (f * 0.5 * (velocities * velocities).sum(dim=2)).sum(
        dim=1, keepdim=True
    ) + g.sum(dim=1, keepdim=True)
    torch.testing.assert_close(energy, expected, rtol=RTOL, atol=ATOL)
