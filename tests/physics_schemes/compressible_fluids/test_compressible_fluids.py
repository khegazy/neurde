# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/physics_schemes/compressible_fluids`: the momentum and energy relaxation times,
the moment projections, and the Maxwellian closures at a gas constant other than 1.

The runtime relaxation is ``tau_F = 1/2 + mu_l / p_l`` with the full local pressure
``p_l = rho_l R_lat T_l`` ([@Saadat2019, Eq. 40]; ``mu = (tau - 1/2) p dt`` with
``dt_l = 1``); the config field is ``dynamic_viscosity``, a TRUE dynamic viscosity
normalized by its own scale factor. The shear-wave decay is the formula-agnostic
empirical check ([@Krueger2017, Ch. 4]: ``u_y = U sin(kx)`` decays as
``exp(-nu k^2 t)`` with ``nu = (tau - 1/2) T``).

R != 1 is the case the closures tests exist for. Every lattice run and every
equation-of-state-anchored physical run has ``R_lat = 1``, where a missing
``R_specific`` factor is an IEEE no-op, so a dropped gas constant is invisible in the
default fleet; it was dropped in the Maxwellian pressure tensor and the heat-flux
enthalpy until the units work restored it. At R = 2 the mistake is a 17% error.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from neurde.config.physics.compressible_fluids import CompressibleFluidsParameters
from neurde.context.units_resolution import resolve_units
from neurde.fields import Fields
from neurde.fields.variables.names import viscous_time_key
from neurde.forcing.energy_population import energy_population_source
from neurde.physics_schemes.compressible_fluids.physics import CompressibleFluids
from neurde.physics_schemes.registry import get_grid_optimizer
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK
from neurde.solver.lbm.forcing.guo import guo_population_projection
from neurde.solver.lbm.physics.compressible_fluids import ENERGY_POPULATION_FACTOR
from neurde.solver.lbm.solver import LBMSolver
from neurde.units.flow_reference import FlowReference
from neurde.units.optimal import ObstacleSpeeds
from pydantic import ValidationError
from tests.support import strategies as st_k
from tests.support.assertions import narrow, present
from tests.support.cases import (
    CASE_SOD_SUBSONIC,
    SOD_EOS_TEMPERATURE_SCALE,
    apply_periodic_box,
    compose_case,
    parameters_of,
)
from tests.support.contexts import complete_physics_parameters, run_numeric
from tests.support.optimal_grid import optimal_cfg
from tests.support.physics import (
    enter_solver_units,
    finalize_observables,
    lattice,
    physics_for,
)
from tests.support.solvers import (
    build_solver,
    fresh_solver_for,
    rollout_from_observables,
    solver_for,
    solver_units,
)
from tests.support.unit_cases import UNIT_CASES, anchor_factors, unit_case_run
from tests.support.units import physics_table

GAS = {
    "prandtl": 0.71,
    "specific_heat_ratio": 1.4,
    "dynamic_viscosity": 0.1,
    "R_specific": 1.0,
}
"""Lattice-frame gas: the gas constant is stated, so none is resolved from a fluid."""


# --------------------------- runtime relation pins ---------------------------- #


def test_physical_authoring_matches_the_dimensional_relation() -> None:
    """
    A PHYSICAL config authors a true dynamic viscosity mu_p, and the realized lattice
    tau satisfies the dimensional relation (float64):

        tau = 1/2 + mu_p / (rho_p * R_p * T_p * dt_p)

    i.e. [@Saadat2019, Eq. 40] with dt restored. ``dynamic_viscosity`` is divided by its
    OWN scale factor C_mu = m L^(2-D) / t, and the equation-of-state temperature hook
    re-derives C_T = C_x^2 / (R_p C_t^2) so R_lat = 1. The removed alternate branch
    read the same field as mu_p / (R_p dt_p), so authoring a real viscosity there was
    off by that factor.
    """
    gas_constant, length, time, rho0 = 287.0, 0.01, 1e-5, 1.2
    viscosity = 1.8e-5
    parameters = {**GAS, "R_specific": gas_constant, "dynamic_viscosity": viscosity}
    scales = {
        "mass": rho0 * length**2,
        "length": length,
        "time": time,
        "temperature": 300.0,  # placeholder; the equation-of-state pin replaces it
    }
    units = physics_table(
        CompressibleFluids,
        D=2,
        scales=scales,
        system="SI",
        parameters=parameters,
    )
    physics = physics_for(CompressibleFluids, parameters, table=units)
    table = enter_solver_units(physics)

    temperature_scale = table.conversion.characteristic_scales["temperature"]
    assert temperature_scale == pytest.approx(length**2 / (gas_constant * time**2))
    assert float(physics.physics_parameters.R_specific) == pytest.approx(1.0, rel=1e-15)

    generator = torch.Generator().manual_seed(7)
    density = 0.5 + torch.rand(1, 1, 6, 6, generator=generator, dtype=torch.float64)
    temperature = 0.2 + 0.3 * torch.rand(
        1, 1, 6, 6, generator=generator, dtype=torch.float64
    )
    tau = physics.get_collision_time_scale(density=density, temperature=temperature)

    expected = 0.5 + viscosity / (
        density
        * present(table["density"].factor)
        * gas_constant
        * temperature
        * temperature_scale
        * time
    )
    torch.testing.assert_close(tau, expected, rtol=1e-13, atol=0.0)


def test_tau_carries_the_lattice_gas_constant() -> None:
    """
    With R_lat != 1 the denominator is the FULL pressure rho R_lat T.

    Dropping R (what the removed alternate branch did) rescales the recovered viscosity
    by exactly R, here a factor of 2: a genuinely different number, not a rounding
    difference.
    """
    physics = physics_for(CompressibleFluids, {**GAS, "R_specific": 2.0})
    density = torch.full((1, 1, 2, 2), 1.0, dtype=torch.float64)
    temperature = torch.full((1, 1, 2, 2), 0.35, dtype=torch.float64)
    mu = float(physics.physics_parameters.dynamic_viscosity)

    tau = physics.get_collision_time_scale(density=density, temperature=temperature)

    torch.testing.assert_close(
        tau, torch.full_like(tau, 0.5 + mu / (2.0 * 0.35)), rtol=1e-14, atol=0.0
    )
    assert not torch.allclose(tau, torch.full_like(tau, 0.5 + mu / 0.35))


def test_the_viscous_time_is_the_viscosity_over_the_pressure_and_the_lbm_tau_adds_half() -> (
    None
):
    """
    ``viscous_time = mu / p`` is what a finite-volume step relaxes by; the LBM's unit
    step carries the half, ``tau_F = 1/2 + viscous_time``.

    The viscosity is a constant ``mu``: doubling the density halves the time.
    """
    physics = physics_for(CompressibleFluids, GAS)
    density = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64).view(1, 1, 3, 1)
    temperature = torch.full_like(density, 0.35)
    mu = float(physics.physics_parameters.dynamic_viscosity)
    R = float(physics.physics_parameters.R_specific)

    relaxation = physics.viscous_time(
        {"density": density, "temperature": temperature}, **physics.lattice_step()
    )
    tau = physics.get_collision_time_scale(density=density, temperature=temperature)

    assert isinstance(relaxation, torch.Tensor)
    torch.testing.assert_close(
        relaxation, mu / (density * R * temperature), rtol=1e-14, atol=0.0
    )
    torch.testing.assert_close(tau - 0.5, relaxation, rtol=1e-13, atol=0.0)
    torch.testing.assert_close(
        relaxation[..., 0, :], 2.0 * relaxation[..., 1, :], rtol=1e-14, atol=0.0
    )


@pytest.mark.property
@given(
    tau_momentum=st_k.finite_floats(0.51, 2.0),
    prandtl=st_k.finite_floats(0.3, 3.0),
)
@settings(max_examples=20)
def test_energy_tau_follows_the_momentum_tau_by_the_prandtl_ratio(
    tau_momentum: float, prandtl: float
) -> None:
    """``tau_G = 1/2 + (tau_F - 1/2) / Pr`` for any stabilized tau_F ([@Saadat2019, Eqs. 40-41])."""
    physics = physics_for(CompressibleFluids, {**GAS, "prandtl": prandtl})

    tau_energy = physics.corrections.tau_energy_from_momentum(
        torch.tensor(tau_momentum, dtype=torch.float64)
    )

    assert float(tau_energy) == pytest.approx(
        0.5 + (tau_momentum - 0.5) / prandtl, rel=1e-14, abs=0.0
    )


def test_a_physical_case_holds_its_lattice_kinematic_viscosity_from_the_build() -> None:
    """The grid pass states the lattice viscosity from the parameters in the solver's
    units, which it ran at build with the context still in the case's: a kinematic
    viscosity written in SI was kept as it stood until the first rollout."""
    nu_lattice = 0.02
    spec = UNIT_CASES["sod"]
    factor = anchor_factors(
        "SI", spec.dim, temperature_scale=SOD_EOS_TEMPERATURE_SCALE
    )["kinematic_viscosity"]
    assert factor != 1.0
    held = {}
    for system, viscosity in (("lattice", nu_lattice), ("SI", nu_lattice * factor)):
        run_cfg = unit_case_run(spec, system)
        parameters = run_cfg.simulation.physics.parameters
        run_cfg.simulation.physics = run_cfg.simulation.physics.model_copy(
            update={
                "parameters": present(parameters).model_copy(
                    update={"dynamic_viscosity": None, "kinematic_viscosity": viscosity}
                )
            }
        )
        physics = kinetic_solver_of(build_solver(run_cfg)[0]).physics
        assert physics is not None
        held[system] = physics.require_kinematic_viscosity_lattice()

    assert float(held["lattice"]) == pytest.approx(nu_lattice, rel=1e-12)
    torch.testing.assert_close(held["SI"], held["lattice"], rtol=1e-12, atol=0.0)


def test_collide_energy_relaxation_uses_stabilized_tau() -> None:
    """
    The energy relaxation takes the STABILIZED tau_F, not the raw one.

    Run the real collide on a state the entropic collision has to intervene on, and
    ``thermal_time_scale`` must follow the stabilized value. Feeding the raw tau_F would
    silently drop the collision's contribution from the energy relaxation (an
    effective-Prandtl drift: a dynamics change).
    """
    solver = fresh_solver_for(
        "testing/minimal_compressible",
        "++discretization.spatial.grid=[8,8]",
        "++discretization.temporal.grid=2",
    )
    solver = kinetic_solver_of(solver)
    generator = torch.Generator().manual_seed(11)
    observables = {
        "density": 1.0 + 0.5 * torch.rand(1, 1, 8, 8, generator=generator).double(),
        "velocity": 0.3 * torch.randn(1, 2, 8, 8, generator=generator).double(),
        "temperature": 0.2 + 0.1 * torch.rand(1, 1, 8, 8, generator=generator).double(),
    }
    with torch.no_grad(), solver_units(solver):
        fields = solver.make_fields(observables=observables, units="lattice")
        fields = solver.seed_populations_from_observables(fields)
        perturbation = 1.0 + 0.5 * torch.rand(
            fields.dists["F"].shape, generator=generator, dtype=torch.float64
        )
        fields.dists["F"] = fields.dists["F"] * perturbation
        fields = solver.collide(fields)

    raw = fields.mesoscopic["time_scale"]
    applied = fields.mesoscopic["momentum_time_scale"]
    prandtl = float(solver.physics.physics_parameters.prandtl)
    assert not torch.allclose(applied, raw), "the collision never intervened"
    torch.testing.assert_close(
        fields.mesoscopic["thermal_time_scale"],
        0.5 + (applied - 0.5) / prandtl,
        rtol=1e-14,
        atol=0.0,
    )
    assert not torch.allclose(
        fields.mesoscopic["thermal_time_scale"], 0.5 + (raw - 0.5) / prandtl
    )
    # what the run records is the physics' time, before the collision: ``tau - 1/2`` of the
    # unstabilized time and that over Pr, while the collision's work is ``entropic_scale``
    torch.testing.assert_close(
        fields.mesoscopic[viscous_time_key("F")], raw - 0.5, rtol=1e-14, atol=0.0
    )
    torch.testing.assert_close(
        fields.mesoscopic["thermal_time"],
        (raw - 0.5) / prandtl,
        rtol=1e-14,
        atol=0.0,
    )


def _collided_stressed_state(
    force: torch.Tensor | None = None,
    scale_calls: list[None] | None = None,
    energy_source: torch.Tensor | None = None,
):
    """The solver, the populations before and the carrier after one real ``collide`` of
    a random state the entropic scale intervenes on, optionally under a momentum
    source or an energy source; each measurement of the scale is appended to
    *scale_calls*."""
    solver = fresh_solver_for(
        "testing/minimal_compressible",
        "++discretization.spatial.grid=[8,8]",
        "++discretization.temporal.grid=2",
    )
    solver = kinetic_solver_of(solver)
    assert isinstance(solver, LBMSolver)
    if scale_calls is not None:
        collision = solver.collision
        assert isinstance(collision, EntropicBGK)
        measure = collision.entropic_scale

        def counted(fields: Fields, **given: torch.Tensor | None) -> None:
            scale_calls.append(None)
            measure(fields, **given)

        object.__setattr__(collision, "entropic_scale", counted)
    generator = torch.Generator().manual_seed(11)
    observables = {
        "density": 1.0 + 0.5 * torch.rand(1, 1, 8, 8, generator=generator).double(),
        "velocity": 0.3 * torch.randn(1, 2, 8, 8, generator=generator).double(),
        "temperature": 0.2 + 0.1 * torch.rand(1, 1, 8, 8, generator=generator).double(),
    }
    with torch.no_grad(), solver_units(solver):
        fields = solver.make_fields(observables=observables, units="lattice")
        fields = solver.seed_populations_from_observables(fields, settle=False)
        fields.dists["F"] = fields.dists["F"] * (
            1.0
            + 0.5
            * torch.rand(
                fields.dists["F"].shape, generator=generator, dtype=torch.float64
            )
        )
        if force is not None:
            fields.forcing["momentum_source"] = force
        if energy_source is not None:
            fields.forcing["energy_source"] = energy_source
        before = {label: fields.dists[label].clone() for label in ("F", "G")}
        fields = solver.collide(fields)
    return solver, before, fields


def test_collide_relaxes_f_by_the_stabilized_tau_and_the_extension_of_its_pressure() -> (
    None
):
    """``F`` relaxes by the stabilized tau toward its equilibrium, and by the same time
    toward the extension of its diagonal pressure by ``(tau - 1/2) d_a Q~_aaa / rho``
    ([@Saadat2021, Eq. 28]): what is left of the relaxation has no mass, no momentum and no
    off-diagonal stress, and the diagonal one the central difference (periodic box) asks
    for. (``G``'s energy flux, which relaxes by ``thermal_time_scale`` beyond its
    quasi-equilibrium, is checked for every collision in ``test_collisions.py``.)"""
    solver, before, fields = _collided_stressed_state()
    applied = fields.mesoscopic["momentum_time_scale"]
    remainder = fields.dists["F_collided"] - (
        before["F"] + (fields.dists["Feq"] - before["F"]) / applied
    )

    nodes = solver.lattice.grad_abscissae
    stress = torch.einsum("nq...,qa,qc->nac...", remainder, nodes, nodes)
    observables = fields.observables
    shift = solver.lattice.shifts.view(1, 2, 1, 1)
    v = observables["velocity"] - shift
    anomaly = (
        observables["density"] * v * (1.0 - 3.0 * observables["temperature"] - v**2)
    )
    expected = torch.zeros_like(stress)
    for axis in range(2):
        q = anomaly[:, axis]
        divergence = 0.5 * (
            torch.roll(q, -1, dims=1 + axis) - torch.roll(q, 1, dims=1 + axis)
        )
        expected[:, axis, axis] = (1.0 - 0.5 / applied[:, 0]) * divergence
    assert float(expected.abs().max()) > 1e-3, "no anomaly to compensate"
    torch.testing.assert_close(stress, expected, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(
        remainder.sum(dim=1), torch.zeros_like(stress[:, 0, 0]), rtol=0, atol=1e-14
    )
    torch.testing.assert_close(
        torch.einsum("nq...,qa->na...", remainder, nodes),
        torch.zeros_like(stress[:, 0]),
        rtol=0,
        atol=1e-14,
    )


def test_the_scale_is_measured_once_per_collide_and_g_reuses_it() -> None:
    """``F`` measures the scale; ``G`` relaxes beside it and takes the
    one ``F`` set rather than asking again."""
    calls: list[None] = []

    _collided_stressed_state(scale_calls=calls)

    assert len(calls) == 1


def test_an_energy_source_enters_g_by_its_weights_at_the_collision_tau() -> None:
    """The source adds ``(1 - 1/(2 tau)) 2 w S`` to the collided ``G``, ``tau`` the time the
    collision relaxed ``G`` by (its zeroth moment relaxes at the momentum's: the Prandtl
    number only moves the heat flux, a share of the population that has no sum), so that
    the energy rises by ``S / rho`` once the half step held back in the populations is
    counted."""
    generator = torch.Generator().manual_seed(7)
    source = 1e-3 * torch.randn(1, 1, 8, 8, generator=generator).double()
    solver, _, fields = _collided_stressed_state(energy_source=source)
    _, _, unsourced = _collided_stressed_state()

    delivered = fields.dists["G_collided"] - unsourced.dists["G_collided"]

    torch.testing.assert_close(
        delivered,
        (1.0 - 0.5 / fields.mesoscopic["momentum_time_scale"])
        * energy_population_source(
            source,
            solver.lattice.weights(fields.observables["temperature"]),
            alpha=ENERGY_POPULATION_FACTOR,
        ),
        rtol=1e-12,
        atol=1e-15,
    )
    assert float(delivered.abs().max()) > 0.0


def test_collide_adds_the_guo_force_to_f_at_the_stabilized_tau() -> None:
    """The momentum source enters ``F`` by Guo's term, read at the stabilized tau, and
    ``G`` is untouched by it."""
    generator = torch.Generator().manual_seed(5)
    force = 1e-3 * torch.randn(1, 2, 8, 8, generator=generator).double()
    solver, before, fields = _collided_stressed_state(force)
    unforced_solver, _, unforced = _collided_stressed_state()
    applied = fields.mesoscopic["momentum_time_scale"]

    delivered = fields.dists["F_collided"] - unforced.dists["F_collided"]

    torch.testing.assert_close(
        delivered,
        (1.0 - 0.5 / applied)
        * guo_population_projection(
            lattice=solver.lattice,
            force=force,
            velocity=fields.observables["velocity"],
            temperature=fields.observables["temperature"],
        ),
        rtol=1e-12,
        atol=1e-15,
    )
    assert float(delivered.abs().max()) > 0.0
    torch.testing.assert_close(
        fields.dists["G_collided"], unforced.dists["G_collided"], rtol=1e-13, atol=1e-15
    )
    assert unforced_solver is not solver


# ------------------- realized vs derived tau (optimal path) ------------------ #


def test_realized_tau_matches_optimal_derivation() -> None:
    """
    A physics configured with the derivation's viscosity realizes the derivation's tau.

    The compressible optimal derivation reports tau1 at the reference state (rho_l = 1,
    T_l = the lattice reference temperature, mu_l = nu_l); the physics must realize the
    same tau there (the compressible analog of the weakly-compressible realized-vs-
    derived cross-check).
    """
    d2q9 = lattice()
    result = get_grid_optimizer("compressible_fluids").optimize(
        optimal_cfg=optimal_cfg(),
        domain_length=None,
        obstacle_speeds=ObstacleSpeeds(),
        lattice=d2q9,
        dim=2,
        parameters={
            "mach": 0.2,
            "reynolds": 100.0,
            "prandtl": 0.71,
            "specific_heat_ratio": 1.4,
            "R_specific": 1.0,
        },
        reference=FlowReference(),
        units=resolve_units("lattice"),
    )
    physics = physics_for(
        CompressibleFluids,
        {**GAS, "dynamic_viscosity": result.plan.lattice["nu_l"]},
        velocity_set=d2q9,
    )

    realized = physics.get_collision_time_scale(
        density=torch.tensor([[1.0]], dtype=torch.float64),
        temperature=torch.tensor([[d2q9.reference_temperature]], dtype=torch.float64),
    )

    # A few ulp: torch's scalar/tensor division may round through reciprocal-multiply,
    # unlike the derivation's pure-Python floats.
    assert realized.item() == pytest.approx(result.plan.lattice["tau1"], rel=1e-15)


# ----------------------- shear-wave decay (measured nu) ---------------------- #


def test_shear_wave_decay_recovers_viscosity() -> None:
    """
    A transverse shear wave on a uniform compressible state decays at the viscosity the
    tau relation implies.

    ``u_y(x) = U sin(kx)`` at rho = 1, T = T0 decays as ``A(t) = A0 exp(-nu k^2 t)``
    with ``nu = (tau - 1/2) T0``; measuring nu validates the runtime tau <-> viscosity
    relation independently of how the formula is written. The case's entropic-BGK
    stack stays (the compressible collide requires a stabilized time scale); on a
    smooth resolved wave the collision is ~identity, and a real deviation SHOULD fail.
    """
    n_x, n_y, n_steps = 32, 4, 90
    t0, tau_target = 0.35, 0.8
    nu = (tau_target - 0.5) * t0
    amplitude = 0.01
    k = 2.0 * math.pi / n_x

    run_cfg = compose_case(CASE_SOD_SUBSONIC)
    apply_periodic_box(run_cfg, (n_x, n_y), steps=n_steps)
    parameters_of(
        run_cfg, CompressibleFluidsParameters
    ).dynamic_viscosity = nu  # mu = (tau - 1/2) rho T0, rho = 1
    solver, _ = build_solver(run_cfg)

    x = torch.arange(n_x, dtype=torch.float64)
    velocity = torch.zeros(1, 2, n_x, n_y, dtype=torch.float64)
    velocity[0, 1] = (amplitude * torch.sin(k * x)).unsqueeze(-1).expand(n_x, n_y)
    observables = {
        "density": torch.ones(1, 1, n_x, n_y, dtype=torch.float64),
        "velocity": velocity,
        "temperature": t0 * torch.ones(1, 1, n_x, n_y, dtype=torch.float64),
    }
    results = rollout_from_observables(solver, observables, steps=n_steps)

    u_y = results["velocity"][0, 1]  # (T, n_x, n_y); step s -> index s-1
    sin_k = torch.sin(k * x)

    def sine_amplitude(step: int) -> float:
        return float(2.0 / n_x * torch.dot(u_y[step - 1].mean(dim=-1), sin_k))

    t1, t2 = 30, 90
    a1, a2 = sine_amplitude(t1), sine_amplitude(t2)
    assert a1 > 0.0 and a2 > 0.0
    measured = -math.log(a2 / a1) / (k**2 * (t2 - t1))
    assert measured == pytest.approx(nu, rel=0.02), (
        f"measured nu {measured:.6g} vs requested {nu:.6g} "
        f"(tau = {tau_target}, T0 = {t0})"
    )


GAS_WITHOUT_VISCOSITY = {k: v for k, v in GAS.items() if k != "dynamic_viscosity"}


def test_the_lattice_viscosity_is_the_kinematic_one_the_case_states() -> None:
    """
    ``nu_l`` is the reference-state kinematic viscosity, not a second derivation.

    The collision relaxes by the dynamic viscosity (``tau = 1/2 + mu/p``), and a case
    that states a kinematic one has ``mu = rho_ref nu``. The freestream closure is
    where a Reynolds number becomes that viscosity, in the case's units
    (``docs/utils/normalization.qmd``, "The relations the bracket evaluates"); under
    ``units: lattice`` a cell count is the length because ``dx_l = 1``.
    """
    physics = physics_for(
        CompressibleFluids,
        {**GAS_WITHOUT_VISCOSITY, "kinematic_viscosity": 0.02},
        grid=(32, 16),
    )

    assert physics.kinematic_viscosity_lattice is not None
    assert float(physics.kinematic_viscosity_lattice) == pytest.approx(0.02, rel=1e-14)
    assert float(physics.physics_parameters.dynamic_viscosity) == pytest.approx(0.02)


def test_the_closed_reynolds_number_and_the_lattice_viscosity_agree() -> None:
    """``nu_l = u L / Re`` for the cylinder, from its freestream closure."""
    physics = kinetic_solver_of(solver_for("flow_around_objects/cylinder")).physics
    assert physics is not None
    parameters = physics.physics_parameters

    assert physics.kinematic_viscosity_lattice is not None
    assert float(physics.kinematic_viscosity_lattice) == pytest.approx(
        float(parameters.reference.velocity * parameters.reference.length)
        / float(parameters.reynolds),
        rel=1e-12,
    )
    assert float(parameters.dynamic_viscosity) == pytest.approx(
        float(physics.kinematic_viscosity_lattice)
    )


def test_an_authored_dynamic_viscosity_derives_no_kinematic_one() -> None:
    """A case that authors a dynamic viscosity relaxes by the tau relation instead."""
    physics = physics_for(
        CompressibleFluids, {**GAS, "dynamic_viscosity": 1.0e-3}, grid=(32, 16)
    )

    assert physics.kinematic_viscosity_lattice is None


def test_a_kinematic_viscosity_gives_the_dynamic_one_through_the_reference_density() -> (
    None
):
    """``mu = rho_ref nu`` in the case's units, whatever they are; unit density if
    unstated."""
    run_cfg = compose_case(CASE_SOD_SUBSONIC)
    completed = narrow(
        complete_physics_parameters(run_cfg), CompressibleFluidsParameters
    )
    assert completed.reference is not None
    kinematic = completed.model_copy(
        update={"dynamic_viscosity": None, "kinematic_viscosity": 2.0e-5}
    )

    def dynamic(density: float | None) -> float:
        reference = present(kinematic.reference).model_copy(update={"density": density})
        parameters = CompressibleFluids.PhysicsParameters.from_case_parameters(
            kinematic.model_copy(update={"reference": reference}),
            numeric=run_numeric(run_cfg),
        )
        return float(parameters.dynamic_viscosity)

    assert dynamic(1.2) == pytest.approx(2.4e-5, rel=1e-12)
    assert dynamic(None) == pytest.approx(2.0e-5, rel=1e-12)


def test_physics_parameters_refuse_a_case_with_no_viscosity() -> None:
    """A reynolds number alone is not a viscosity until the freestream closes it."""
    run_cfg = compose_case(CASE_SOD_SUBSONIC)
    completed = narrow(
        complete_physics_parameters(run_cfg), CompressibleFluidsParameters
    )
    open_ = completed.model_copy(
        update={
            "dynamic_viscosity": None,
            "kinematic_viscosity": None,
            "reynolds": 100.0,
        }
    )

    with pytest.raises(ValueError, match="dynamic_viscosity or kinematic_viscosity"):
        CompressibleFluids.PhysicsParameters.from_case_parameters(
            open_, numeric=run_numeric(run_cfg)
        )


VISCOSITY_PAIRS = [
    ("dynamic_viscosity", "kinematic_viscosity"),
    ("dynamic_viscosity", "reynolds"),
    ("kinematic_viscosity", "reynolds"),
]


@pytest.mark.parametrize(("first", "second"), VISCOSITY_PAIRS)
def test_a_viscosity_is_authored_once(first: str, second: str) -> None:
    """Each statement of the viscosity is another answer; the case says which it
    means."""
    with pytest.raises(ValidationError, match="exactly one"):
        CompressibleFluidsParameters.model_validate(
            {**GAS_WITHOUT_VISCOSITY, first: 0.1, second: 100.0}
        )


@pytest.mark.parametrize(
    "field", ["dynamic_viscosity", "kinematic_viscosity", "reynolds", "prandtl"]
)
def test_a_transport_coefficient_is_positive(field: str) -> None:
    parameters = {**GAS_WITHOUT_VISCOSITY, "dynamic_viscosity": 0.1}
    if field == "reynolds":
        del parameters["dynamic_viscosity"]
    parameters[field] = -1.0
    if field == "kinematic_viscosity":
        del parameters["dynamic_viscosity"]

    with pytest.raises(ValidationError, match="must be positive"):
        CompressibleFluidsParameters.model_validate(parameters)


def test_the_compose_closed_block_carries_every_viscosity() -> None:
    """The closure fills the others in; only the authored block is held to one."""
    values: dict[str, Any] = {
        **GAS,
        "kinematic_viscosity": 0.1,
        "reynolds": 0.0,
        "mach": 0.0,
    }
    closed = narrow(
        CompressibleFluidsParameters.validate_compose_closed(
            CompressibleFluidsParameters.model_construct(**values)
        ),
        CompressibleFluidsParameters,
    )

    assert closed.dynamic_viscosity == closed.kinematic_viscosity == 0.1
    assert closed.reynolds == 0.0


# ------------------------------ moment closures ------------------------------ #

R_SPECIFIC = 2.0
GAMMA = 1.4
"""A non-unit gas constant with a consistent heat capacity ``Cv = R / (gamma - 1)``."""


def _state(n: int = 2) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A uniform, gently moving state (small Ma keeps the closures in range)."""
    density = torch.full((1, 1, n, n), 1.2, dtype=torch.float64)
    temperature = torch.full((1, 1, n, n), 0.25, dtype=torch.float64)
    velocity = torch.zeros(1, 2, n, n, dtype=torch.float64)
    velocity[:, 0] = 0.05
    velocity[:, 1] = -0.03
    return density, velocity, temperature


def test_compressible_pressure_tensor_carries_the_gas_constant() -> None:
    """
    The Maxwellian pressure tensor is rho u u + rho R T delta, and its isotropic part is
    the physics' own scalar pressure.

    The gas constant lives here for the compressible physics. Pinned at R != 1, where a
    dropped R is a factor-of-R error in the isotropic part rather than a no-op
    ([@Saadat2019, Eqs. 11-12]).
    """
    physics = physics_for(
        CompressibleFluids,
        {**GAS, "specific_heat_ratio": GAMMA, "R_specific": R_SPECIFIC},
    )
    density, velocity, temperature = _state()

    tensor = physics.corrections.get_maxwellian_momentum_flux_tensor(
        Fields.ephemeral(
            observables={
                "density": density,
                "velocity": velocity,
                "temperature": temperature,
            }
        )
    )
    scalar = physics.get_pressure({"density": density, "temperature": temperature})

    expected = torch.einsum("bd...,be...->bde...", density * velocity, velocity)
    idxs = torch.arange(2)
    expected[:, idxs, idxs] += density * R_SPECIFIC * temperature
    torch.testing.assert_close(tensor, expected, rtol=1e-14, atol=0.0)
    for axis in range(2):
        torch.testing.assert_close(
            (tensor[:, axis, axis] - density[:, 0] * velocity[:, axis] ** 2).unsqueeze(
                1
            ),
            scalar,
            rtol=1e-14,
            atol=0.0,
        )
    assert not torch.allclose(
        tensor[:, 0, 0] - density[:, 0] * velocity[:, 0] ** 2,
        (density * temperature)[:, 0],
        rtol=1e-6,
        atol=0.0,
    )


def test_compressible_energy_temperature_pressure_chain() -> None:
    """
    Each link of the compressible chain, evaluated independently.

    ``specific_energy = (sum_q G_q) / (2 rho)``, then ``T = (2E - |u|^2) / (2 Cv)`` (the
    specific total energy is ``Cv T + |u|^2/2``), then the ideal-gas ``p = rho R T``.
    Each link feeds the next: a factor-of-two slip in the energy moment would surface as
    a plausible-looking temperature rather than an obvious failure.
    """
    physics = physics_for(CompressibleFluids, GAS)
    generator = torch.Generator().manual_seed(20260820)
    F = 0.05 + torch.rand(1, 9, 4, 3, generator=generator, dtype=torch.float64)
    G = 0.05 + torch.rand(1, 9, 4, 3, generator=generator, dtype=torch.float64)

    observables = finalize_observables(physics, {"F": F, "G": G})

    density = F.sum(dim=1, keepdim=True)
    torch.testing.assert_close(observables["density"], density, rtol=1e-14, atol=0.0)
    energy = G.sum(dim=1, keepdim=True) * 0.5 / density
    torch.testing.assert_close(
        observables["specific_energy"], energy, rtol=1e-14, atol=0.0
    )
    cv = float(physics.physics_parameters.R_specific) / (
        float(physics.physics_parameters.specific_heat_ratio) - 1.0
    )
    u_squared = (observables["velocity"] ** 2).sum(dim=1, keepdim=True)
    expected_temperature = (2.0 * energy - u_squared) / (2.0 * cv)
    torch.testing.assert_close(
        observables["temperature"], expected_temperature, rtol=1e-12, atol=0.0
    )
    torch.testing.assert_close(
        observables["pressure"],
        density
        * float(physics.physics_parameters.R_specific)
        * observables["temperature"],
        rtol=1e-13,
        atol=0.0,
    )


R_AIR_SI = 287.05502277438535  # R_universal / M_air in J / (kg K)


GAS_CONSTANT_BY_UNIT_SYSTEM = pytest.mark.parametrize(
    ("unit_system", "gas_constant"),
    [
        pytest.param("lattice", 1.0, id="lattice_gamma_only"),
        pytest.param("SI", R_AIR_SI, id="si_default_air"),
    ],
)


@GAS_CONSTANT_BY_UNIT_SYSTEM
def test_the_equation_of_state_pins_the_temperature_scale_to_the_gas_constant(
    unit_system: str, gas_constant: float
) -> None:
    """
    ``T_scale = length^2 / (R time^2)``, so the lattice gas constant is 1.

    The sod config is gamma-only: under the lattice system ``R_specific`` resolves to 1,
    and under SI it resolves from the default fluid (air). The scale is answered from
    the class and the authored parameters, before any physics exists.
    """
    parameters = parameters_of(
        compose_case(CASE_SOD_SUBSONIC), CompressibleFluidsParameters
    )

    scale = CompressibleFluids.PhysicsParameters.eos_temperature_scale(
        parameters, length=2.0, time=4.0, units=resolve_units(unit_system)
    )

    assert scale == pytest.approx(2.0**2 / (gas_constant * 4.0**2), rel=1e-12)


@GAS_CONSTANT_BY_UNIT_SYSTEM
def test_the_physics_parameters_carry_the_gas_constant_of_the_unit_system(
    unit_system: str, gas_constant: float
) -> None:
    """The gas constant is resolved against the unit system when the parameters are
    built, the same value the temperature scale was pinned with."""
    run_cfg = compose_case(CASE_SOD_SUBSONIC)
    completed = narrow(
        complete_physics_parameters(run_cfg), CompressibleFluidsParameters
    )

    parameters = CompressibleFluids.PhysicsParameters.from_case_parameters(
        completed, numeric=run_numeric(run_cfg), units=resolve_units(unit_system)
    )

    assert float(parameters.R_specific) == pytest.approx(gas_constant, rel=1e-12)


def test_the_energy_population_has_twice_the_source_as_its_sum() -> None:
    """``sum_i Phi_i = 2 S``: ``sum G = 2 rho E``."""
    d2q9 = lattice("D2Q9")
    temperature = torch.full(
        (1, 1, 4, 4), d2q9.reference_temperature, dtype=torch.float64
    )
    source = torch.full((1, 1, 4, 4), 1.0e-3, dtype=torch.float64)

    population = energy_population_source(
        source, d2q9.weights(temperature), alpha=ENERGY_POPULATION_FACTOR
    )

    torch.testing.assert_close(
        population.sum(dim=1, keepdim=True), 2.0 * source, atol=1e-12, rtol=0
    )


def test_the_energy_population_follows_the_weights_at_the_temperature() -> None:
    d2q9 = lattice("D2Q9")
    temperature = torch.full((1, 1, 4, 4), 0.25, dtype=torch.float64)
    source = torch.full((1, 1, 4, 4), 1.0e-3, dtype=torch.float64)

    population = energy_population_source(
        source, d2q9.weights(temperature), alpha=ENERGY_POPULATION_FACTOR
    )

    weights = d2q9.weights(temperature)
    torch.testing.assert_close(population, 2.0 * weights * source)


def test_an_energy_source_with_a_component_axis_is_refused() -> None:
    d2q9 = lattice("D2Q9")
    temperature = torch.full((1, 1, 4, 4), 0.25, dtype=torch.float64)

    with pytest.raises(ValueError, match="energy_source_density must be"):
        energy_population_source(
            torch.zeros(1, 2, 4, 4),
            d2q9.weights(temperature),
            alpha=ENERGY_POPULATION_FACTOR,
        )
