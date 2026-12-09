# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The Prandtl number of the finite-volume solver [@Kallikounis2024].

The heat flux of the populations relaxes at ``tau_2 = tau_1 / Pr`` while the rest relaxes at
``tau_1`` [@Kallikounis2024, Eqs. 76-77, 84-91]. The part of a population that carries
the heat flux is its quasi-equilibrium excess ``f* - f^eq`` / ``g* - g^eq`` (`neurde/kinetic/equilibria.py`),
and the solver gives that part its own trapezoid, so the net relaxation is the one at ``tau_2``
for any ``dt / tau`` (the paper's explicit half steps around the update are unstable once
``dt`` is a few ``tau_1``).
"""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given, settings
from neurde.initialization.state import initial_state
from neurde.kinetic.contracts import GradPopulationContract
from neurde.kinetic.moments import (
    first_moment,
    second_moment_trace,
    third_moment,
    zeroth_moment,
)
from neurde.solver.finite_volume.physics.compressible_fluids import (
    centred_nodes,
    prandtl_energy_flux_part,
    prandtl_heat_flux_part,
)
from tests.support import strategies as st_k
from tests.support.assertions import ATOL, RTOL
from tests.support.cases import compose_case
from tests.support.fields import uniform_fields
from tests.support.finite_volume_solver import ensure_trial_clock, finite_volume_solver
from tests.support.solvers import build_finite_volume, solver_default_dtype, solver_for

SMALL_2D = (
    "testing/finite_volume_2d_uniform",
    "case.discretization.spatial.grid=[6,6]",
)


def perturbed(shape: torch.Size, seed: int) -> torch.Tensor:
    return (
        torch.rand(shape, generator=torch.Generator().manual_seed(seed)).double() - 0.5
    )


def rest() -> torch.Tensor:
    """The velocity ``0`` of a fluid at rest in every cell, the lattice's own frame."""
    return torch.zeros((1, 2, 6, 6), dtype=torch.float64)


@given(seed=st_k.seeds())
@settings(max_examples=10)
def test_the_heat_flux_excess_of_f_has_the_third_moment_of_f_and_no_conserved_moment(
    seed: int,
) -> None:
    """``f* - f^eq`` is built to keep ``Q = sum e e e f`` and to carry no density, momentum or
    energy: adding it to ``f`` changes the heat flux and nothing the observables are made of."""
    lattice = finite_volume_solver(solver_for(*SMALL_2D)).kinetics.lattice_for(
        GradPopulationContract.F
    )
    f = perturbed(torch.Size((1, lattice.Q, 6, 6)), seed)

    excess = prandtl_heat_flux_part(
        f,
        lattice.velocities,
        lattice.reference_temperature,
        lattice.static_weights,
        about=rest(),
    )

    torch.testing.assert_close(
        third_moment(excess, lattice.velocities),
        third_moment(f, lattice.velocities),
        rtol=RTOL,
        atol=ATOL,
    )
    for conserved in (
        zeroth_moment(excess),
        first_moment(excess, lattice.velocities),
        second_moment_trace(excess, lattice.velocities),
    ):
        assert float(conserved.abs().max()) < 1e-12


@given(seed=st_k.seeds())
@settings(max_examples=10)
def test_the_energy_flux_excess_of_g_has_the_first_moment_of_g_and_no_energy(
    seed: int,
) -> None:
    """``g* - g^eq = W varsigma . e / T`` keeps ``varsigma = sum e g`` and has no internal
    energy, so ``g``'s zeroth moment (and the temperature) is untouched."""
    lattice = finite_volume_solver(solver_for(*SMALL_2D)).kinetics.lattice_for(
        GradPopulationContract.G
    )
    g = perturbed(torch.Size((1, lattice.Q, 6, 6)), seed)

    excess = prandtl_energy_flux_part(
        g,
        lattice.velocities,
        lattice.reference_temperature,
        lattice.static_weights,
        about=rest(),
    )

    torch.testing.assert_close(
        first_moment(excess, lattice.velocities),
        first_moment(g, lattice.velocities),
        rtol=RTOL,
        atol=ATOL,
    )
    assert float(zeroth_moment(excess).abs().max()) < 1e-12


@given(seed=st_k.seeds())
@settings(max_examples=10)
def test_the_excess_of_a_population_on_the_lattice_nodes_has_the_third_moment_about_the_fluid(
    seed: int,
) -> None:
    """A population held on the lattice's own nodes is not centred on its cell's fluid,
    so the heat flux it carries is ``sum (c - u)^3 f`` and the excess has that for its
    third moment on the nodes themselves, and no density, momentum or energy."""
    lattice = finite_volume_solver(solver_for(*SMALL_2D)).kinetics.lattice_for(
        GradPopulationContract.F
    )
    f = perturbed(torch.Size((1, lattice.Q, 6, 6)), seed)
    u = perturbed(torch.Size((1, 2, 6, 6)), seed + 1)

    excess = prandtl_heat_flux_part(
        f,
        lattice.velocities,
        lattice.reference_temperature,
        lattice.static_weights,
        about=u,
    )

    torch.testing.assert_close(
        third_moment(excess, lattice.velocities),
        third_moment(f, centred_nodes(lattice.velocities, u)),
        rtol=RTOL,
        atol=ATOL,
    )
    for conserved in (
        zeroth_moment(excess),
        first_moment(excess, lattice.velocities),
        second_moment_trace(excess, lattice.velocities),
    ):
        assert float(conserved.abs().max()) < 1e-12


@given(seed=st_k.seeds())
@settings(max_examples=10)
def test_the_energy_flux_excess_on_the_lattice_nodes_has_the_first_moment_about_the_fluid(
    seed: int,
) -> None:
    lattice = finite_volume_solver(solver_for(*SMALL_2D)).kinetics.lattice_for(
        GradPopulationContract.G
    )
    g = perturbed(torch.Size((1, lattice.Q, 6, 6)), seed)
    u = perturbed(torch.Size((1, 2, 6, 6)), seed + 1)

    excess = prandtl_energy_flux_part(
        g,
        lattice.velocities,
        lattice.reference_temperature,
        lattice.static_weights,
        about=u,
    )

    torch.testing.assert_close(
        first_moment(excess, lattice.velocities),
        first_moment(g, centred_nodes(lattice.velocities, u)),
        rtol=RTOL,
        atol=ATOL,
    )
    assert float(zeroth_moment(excess).abs().max()) < 1e-12


@given(seed=st_k.seeds(), theta=st_k.finite_floats(0.2, 3.0))
@settings(max_examples=10)
def test_the_excess_depends_on_the_nodes_only_through_their_scaled_variance(
    seed: int, theta: float
) -> None:
    """Nodes ``sqrt(theta) c`` of variance ``theta`` are the nodes ``c`` of variance
    one, so both excesses are unchanged (the shipped lattices all have ``theta = 1``,
    which would hide a dropped ``theta``)."""
    lattice_f = finite_volume_solver(solver_for(*SMALL_2D)).kinetics.lattice_for(
        GradPopulationContract.F
    )
    lattice_g = finite_volume_solver(solver_for(*SMALL_2D)).kinetics.lattice_for(
        GradPopulationContract.G
    )
    f = perturbed(torch.Size((1, lattice_f.Q, 6, 6)), seed)
    g = perturbed(torch.Size((1, lattice_g.Q, 6, 6)), seed + 1)
    scaled_f = math.sqrt(theta) * lattice_f.velocities
    scaled_g = math.sqrt(theta) * lattice_g.velocities

    torch.testing.assert_close(
        prandtl_heat_flux_part(
            f, scaled_f, theta, lattice_f.static_weights, about=rest()
        ),
        prandtl_heat_flux_part(
            f, lattice_f.velocities, 1.0, lattice_f.static_weights, about=rest()
        ),
        rtol=1e-11,
        atol=1e-13,
    )
    torch.testing.assert_close(
        prandtl_energy_flux_part(
            g, scaled_g, theta, lattice_g.static_weights, about=rest()
        ),
        prandtl_energy_flux_part(
            g, lattice_g.velocities, 1.0, lattice_g.static_weights, about=rest()
        ),
        rtol=1e-11,
        atol=1e-13,
    )


def uniform_box(
    prandtl: float,
    viscosity: float,
    *,
    velocity: float,
    pressure: float,
):
    """A periodic 1-D box of a gas moving at *velocity* with a heat flux in every cell and
    nothing else: no gradient, so the collision is all that acts. Returns the solver, its
    fields and the nodes of the two populations."""
    overrides = (
        "boundary_conditions=periodic_1d",
        "case.discretization.spatial.grid=[16]",
        f"++case.physics.parameters.dynamic_viscosity={viscosity}",
        f"++case.physics.parameters.prandtl={prandtl}",
    )
    run_cfg = compose_case("testing/finite_volume_raw_sod", overrides)
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    with solver_default_dtype(solver):
        fields = solver.seed_populations_from_observables(
            initial_state(
                solver,
                run_cfg,
                lambda x: {
                    "density": torch.ones_like(x),
                    "velocity": velocity * torch.ones_like(x),
                    "pressure": pressure * torch.ones_like(x),
                },
            )
        )
        lattice_f = solver.kinetics.lattice_for(GradPopulationContract.F)
        lattice_g = solver.kinetics.lattice_for(GradPopulationContract.G)
        # the same in every cell, and small enough to leave every population positive
        f_shape, g_shape = fields.dists["ft"].shape, fields.dists["gt"].shape
        f_noise = perturbed(torch.Size((1, f_shape[1], 1)), 3).expand(f_shape)
        g_noise = perturbed(torch.Size((1, g_shape[1], 1)), 4).expand(g_shape)
        about = fields.observables["velocity"]
        fields.dists["ft"] = fields.dists["ft"] + 1e-4 * prandtl_heat_flux_part(
            f_noise,
            lattice_f.velocities,
            lattice_f.reference_temperature,
            lattice_f.static_weights,
            about=about,
        )
        fields.dists["gt"] = fields.dists["gt"] + 1e-4 * prandtl_energy_flux_part(
            g_noise,
            lattice_g.velocities,
            lattice_g.reference_temperature,
            lattice_g.static_weights,
            about=about,
        )
    return solver, fields, (lattice_f.velocities, lattice_g.velocities)


@pytest.mark.parametrize(
    ("prandtl", "viscosity"),
    [(1.0, 5e-3), (0.71, 5e-3), (0.4, 5e-3), (0.71, 5e-4), (0.71, 5e-5)],
    ids=("Pr1", "Pr0.71", "Pr0.4", "Pr0.71-dt-over-tau-2", "Pr0.71-stiff"),
)
@pytest.mark.parametrize(
    ("velocity", "pressure"), [(0.0, 0.8), (0.3, 0.8)], ids=("rest", "moving")
)
def test_a_step_relaxes_the_heat_flux_at_the_thermal_time(
    prandtl: float, viscosity: float, velocity: float, pressure: float
) -> None:
    """In a box with no gradient one accepted step multiplies the heat flux by the
    trapezoid factor ``(1 - y) / (1 + y)`` of ``tau_2 = tau_1 / Pr``, ``y = dt / (2 tau_2)``,
    whether ``dt`` is a fraction of ``tau`` or ten times it (the factor is then negative,
    and well below one in magnitude). On the lattice's own nodes the heat flux is the
    one about the fluid, which moves."""
    solver, fields, (nodes_f, nodes_g) = uniform_box(
        prandtl, viscosity, velocity=velocity, pressure=pressure
    )
    solver = finite_volume_solver(solver)
    ensure_trial_clock(solver, fields)
    tau = viscosity / pressure
    about = fields.observables["velocity"]
    nodes_f, nodes_g = centred_nodes(nodes_f, about), centred_nodes(nodes_g, about)
    before_f = third_moment(fields.dists["ft"], nodes_f)
    before_g = first_moment(fields.dists["gt"], nodes_g)

    with torch.no_grad(), solver_default_dtype(solver):
        result = solver.step(fields)

    assert result.accepted
    assert result.rejects == 0
    y = float(result.dt) / (2.0 * tau / prandtl)
    expected = (1.0 - y) / (1.0 + y)
    after_f = third_moment(result.fields.dists["ft"], nodes_f)
    after_g = first_moment(result.fields.dists["gt"], nodes_g)
    for before, after in ((before_f, after_f), (before_g, after_g)):
        factor = float((after * before).sum() / (before * before).sum())
        assert factor == pytest.approx(expected, rel=1e-6, abs=1e-12)
        assert math.copysign(1.0, factor) == math.copysign(1.0, expected)


def test_the_solver_without_a_heat_flux_is_the_solver_at_unit_prandtl() -> None:
    """At ``Pr = 1`` the two times are one and there is no heat-flux part to treat."""
    solver = solver_for(
        "testing/finite_volume_raw_sod",
        "case.discretization.spatial.grid=[8]",
        "++case.physics.parameters.prandtl=1.0",
    )
    solver = finite_volume_solver(solver)
    fields = uniform_fields(solver)
    solver.collision.viscous_time(fields, 1.0)

    assert solver.physics.heat_flux(fields, solver.kinetics) is None


@pytest.mark.parametrize(("prandtl", "unit"), [(1.0, True), (0.71, False)])
def test_the_unit_prandtl_flag_is_the_parameters_and_both_cases_have_their_heat_flux(
    prandtl: float, unit: bool
) -> None:
    """The flag is a Python bool read from the physics' parameters (not a device tensor
    asked for on every step), and it is what decides whether there is a heat-flux
    part."""
    solver = solver_for(
        "testing/finite_volume_raw_sod",
        "case.discretization.spatial.grid=[8]",
        f"++case.physics.parameters.prandtl={prandtl}",
    )
    solver = finite_volume_solver(solver)
    fields = uniform_fields(solver)
    solver.collision.viscous_time(fields, 1.0)

    assert solver.kinetics.unit_prandtl is unit
    assert (solver.physics.heat_flux(fields, solver.kinetics) is None) is unit
