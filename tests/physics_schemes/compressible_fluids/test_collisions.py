# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/physics_schemes/compressible_fluids` under every collision that can relax its
mass population: BGK, entropic BGK, MRT and the two regularized collisions.

The physics corrects the energy population by the relaxation time the mass population's
collision applied (``momentum_time_scale``, which the solver publishes for every
collision), so the transport the physics states must come out the same under each. Oracles
on a periodic box with no lattice shift, each independent of the collision:

- a transverse shear wave decays at ``nu = (tau - 1/2) T0`` ([@Krueger2017, Ch. 4]);
- the entropy mode (``rho T`` uniform, ``u = 0``; measured by the entropy perturbation
  ``d rho / rho - d p / (gamma p)``, which the acoustic modes do not carry) decays at the
  same rate under every collision, at a rate inversely proportional to the Prandtl number
  ([@Saadat2021, Eq. 95], ``kappa = C_p (1/omega_1 - 1/2) p``), and the viscous heating of a
  shear wave does not move with it ([@Saadat2021, Eq. 85]: it is ``(1/omega - 1/2) u . Z``);
- mass, momentum and energy are conserved to roundoff;
- one real ``collide`` of a stressed state leaves the time the physics' relaxation implies
  (``time_scale`` for every collision but the entropic one, which stabilizes it), the
  Prandtl time of it (``thermal_time_scale = 1/2 + (tau - 1/2) / Pr``) and, in the energy flux of
  ``G``, ``q' - q_eq = (1 - omega_1)(q - q_eq) - (omega - omega_1)(q* - q_eq)`` with
  ``q* - q_eq = 2 u . (Pi - Pi_eq + 1/2 d_a Q~_aaa)`` ([@Saadat2021, Eqs. 2, 46]).

and, with the energy-flux tensor of ``G`` fixed, the entropy mode decays at the thermal
diffusivity ``nu / Pr`` at any adiabatic exponent, and at the rate it has at rest in a gas
that moves (``docs/kinetic-theory/compressible.qmd``).
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.config.physics.compressible_fluids import CompressibleFluidsParameters
from neurde.physics_schemes.compressible_fluids.physics import CompressibleFluids
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from tests.support.cases import CASE_SOD_SUBSONIC, apply_periodic_box, compose_case
from tests.support.solvers import (
    build_solver,
    rollout_from_observables,
    solver_units,
)

COLLISIONS = [
    "bgk/bgk",
    "entropic/numeric/piecewise",
    "mrt/mrt",
    "mrt/regularized",
    "mrt/recursive_regularized",
]
"""Every collision the compressible physics accepts (KBC is refused at build)."""

N_X, N_Y = 32, 4
T0, TAU = 0.35, 0.8
NU = (TAU - 0.5) * T0
"""Kinematic viscosity at ``rho = 1``: the case's ``dynamic_viscosity`` is ``mu``."""
K = 2.0 * math.pi / N_X


def periodic_solver(
    collision: str,
    steps: int,
    *,
    prandtl: float | None = None,
    gamma: float | None = None,
    temperature: float = T0,
    energy_closure: str = "levermore",
) -> BaseSolver:
    """A periodic box whose viscosity is ``(TAU - 1/2) * temperature`` at ``rho = 1``,
    its energy population closed by *energy_closure*."""
    run_cfg = compose_case(
        CASE_SOD_SUBSONIC,
        [
            f"collision@case.collision={collision}",
            # The case's body sets the bands of the piecewise method.
            *(
                ()
                if collision == "entropic/numeric/piecewise"
                else ("~case.collision.scales",)
            ),
            f"++case.equilibrium_closure.G={energy_closure}",
        ],
    )
    apply_periodic_box(run_cfg, (N_X, N_Y), steps=steps)
    parameters = run_cfg.case.physics.parameters
    assert isinstance(parameters, CompressibleFluidsParameters)
    parameters.dynamic_viscosity = (TAU - 0.5) * temperature
    if prandtl is not None:
        parameters.prandtl = prandtl
    if gamma is not None:
        parameters.specific_heat_ratio = gamma
    solver, _ = build_solver(run_cfg)
    return solver


def uniform(value: float) -> torch.Tensor:
    return value * torch.ones(1, 1, N_X, N_Y, dtype=torch.float64)


def wave(amplitude: float) -> torch.Tensor:
    """``amplitude sin(k x)`` on the box, shape ``(N_X, N_Y)``."""
    x = torch.arange(N_X, dtype=torch.float64)
    return (amplitude * torch.sin(K * x)).unsqueeze(-1).expand(N_X, N_Y)


def decay_rate(series: torch.Tensor, first: int, last: int) -> float:
    """``-d ln A / dt`` of the wave ``A sin(kx + phase)`` in *series* ``(T, N_X, N_Y)``
    between two steps (step ``s`` is index ``s - 1``): its modulus, since a wave in a
    moving gas is carried along the box."""
    x = torch.arange(N_X, dtype=torch.float64)
    sin_k, cos_k = torch.sin(K * x), torch.cos(K * x)

    def amplitude(step: int) -> float:
        along_x = series[step - 1].mean(dim=-1)
        return (
            2.0
            / N_X
            * math.hypot(
                float(torch.dot(along_x, sin_k)), float(torch.dot(along_x, cos_k))
            )
        )

    return -math.log(amplitude(last) / amplitude(first)) / (last - first)


@pytest.mark.parametrize("collision", COLLISIONS)
def test_a_shear_wave_decays_at_the_viscosity_whatever_the_collision(
    collision: str,
) -> None:
    steps = 90
    solver = periodic_solver(collision, steps)
    velocity = torch.zeros(1, 2, N_X, N_Y, dtype=torch.float64)
    velocity[0, 1] = wave(0.01)
    observables = {
        "density": uniform(1.0),
        "velocity": velocity,
        "temperature": uniform(T0),
    }

    results = rollout_from_observables(solver, observables, steps=steps)

    measured = decay_rate(results["velocity"][0, 1], 30, steps) / K**2
    assert measured == pytest.approx(NU, rel=0.02), collision


def entropy_mode_rate(
    collision: str,
    prandtl: float | None = None,
    *,
    gamma: float | None = None,
    temperature: float = T0,
    flow: float = 0.0,
    energy_closure: str = "levermore",
) -> float:
    """Decay rate of the entropy perturbation ``d rho / rho - d p / (gamma p)`` of an
    isobaric temperature wave along ``x`` in a gas flowing along ``x`` at *flow*, over
    steps 30 to 90."""
    steps = 90
    solver = periodic_solver(
        collision,
        steps,
        prandtl=prandtl,
        gamma=gamma,
        temperature=temperature,
        energy_closure=energy_closure,
    )
    physics = kinetic_solver_of(solver).physics
    assert isinstance(physics, CompressibleFluids)
    ratio = float(physics.physics_parameters.specific_heat_ratio)
    profile = temperature * (1.0 + 0.01 * wave(1.0)).unsqueeze(0).unsqueeze(0)
    velocity = torch.zeros(1, 2, N_X, N_Y, dtype=torch.float64)
    velocity[:, 0] = flow
    observables = {
        "density": temperature / profile,
        "velocity": velocity,
        "temperature": profile,
    }
    results = rollout_from_observables(solver, observables, steps=steps)
    d_rho = results["density"][0, 0] - 1.0
    d_temperature = results["temperature"][0, 0] / temperature - 1.0
    entropy = d_rho - (d_rho + d_temperature) / ratio
    return decay_rate(entropy, 30, steps)


@pytest.mark.parametrize(
    "collision", [name for name in COLLISIONS if name != "bgk/bgk"]
)
def test_the_entropy_mode_decays_at_the_rate_it_does_under_bgk(collision: str) -> None:
    """The collision relaxes the mass population; the energy population's conduction is
    the physics', so the thermal diffusivity does not move with it."""
    rate = entropy_mode_rate(collision)

    assert rate == pytest.approx(entropy_mode_rate("bgk/bgk"), rel=5e-3), collision


@pytest.mark.parametrize("collision", ["bgk/bgk", "entropic/numeric/piecewise"])
def test_the_entropy_mode_decays_at_a_rate_inversely_proportional_to_the_prandtl_number(
    collision: str,
) -> None:
    rates = {pr: entropy_mode_rate(collision, pr) for pr in (0.5, 1.0, 2.0)}

    assert rates[0.5] * 0.5 == pytest.approx(rates[1.0], rel=0.03), rates
    assert rates[2.0] * 2.0 == pytest.approx(rates[1.0], rel=0.03), rates


ENERGY_CLOSURES = ["levermore", "extended"]
"""The closures of ``G``: the maximum-entropy one that fixes the energy and its flux
(the default; the physics compensates the flux of the energy flux it lacks) and the
product form, which carries it."""


@pytest.mark.parametrize(
    ("closure", "gamma", "prandtl"),
    [
        ("levermore", 1.4, 0.71),
        ("levermore", 5 / 3, 0.5),
        ("levermore", 2.0, 1.0),
        ("extended", 1.4, 0.71),
        ("extended", 5 / 3, 0.5),
        # not ("extended", 2.0, 1.0): the box is at T = 0.35, past the product form's
        # T_c = 1 - 1 / sqrt(1 + C_v / D) = 0.18 at gamma = 2 (|lambda| 1.58 at nu = 0.105)
        # and past T* = 1/3. gamma = 1.4 is stable at this viscosity (nu = 0.105 widens the
        # edge); gamma = 5/3 is weakly unstable (1.027) and a smooth wave does not excite
        # it in 90 steps (docs/notes/research/levermore_g_bulk_instability.md).
    ],
)
def test_the_entropy_mode_decays_at_the_thermal_diffusivity(
    closure: str, gamma: float, prandtl: float
) -> None:
    """``chi = kappa / (rho C_p) = nu / Pr``, whatever the adiabatic exponent: it needs
    the flux of the energy flux to be ``2 p C_p T`` at rest, which the product form
    carries and the physics restores for the maximum-entropy closure (without that its
    rate is ``1 / gamma`` of this: ``docs/kinetic-theory/compressible.qmd``)."""
    rate = entropy_mode_rate("bgk/bgk", prandtl, gamma=gamma, energy_closure=closure)

    assert rate / K**2 == pytest.approx(NU / prandtl, rel=0.03)


@pytest.mark.parametrize("flow", [0.2, 0.3])
@pytest.mark.parametrize("closure", ENERGY_CLOSURES)
def test_the_entropy_mode_decays_at_a_rate_the_speed_of_the_gas_does_not_move(
    closure: str, flow: float
) -> None:
    """A wave along a flow at ``T = 0.2``, ``gamma = 1.4`` decays at the rate it has at
    rest: the diagonal third-moment anomaly of the lattice and the flux of the energy
    flux, both ``O(u^2 / T)``, are compensated. Without the first the rate is 28 % too
    high at ``u = 0.2``; without the second it is a quarter of the rate at rest there, and
    negative at ``u = 0.3`` (the gas is thermally unstable)."""
    at_rest = entropy_mode_rate(
        "bgk/bgk", 0.71, temperature=0.2, energy_closure=closure
    )
    moving = entropy_mode_rate(
        "bgk/bgk", 0.71, temperature=0.2, flow=flow, energy_closure=closure
    )

    assert moving == pytest.approx(at_rest, rel=0.02)


@pytest.mark.parametrize("prandtl", [0.71, 2.0])
def test_the_viscous_heating_of_a_shear_wave_does_not_move_with_the_prandtl_number(
    prandtl: float,
) -> None:
    """
    The mean heating is the kinetic energy the viscosity removes, whatever the.

    conductivity; its distribution in ``x`` (the ``cos 2kx`` content after a few steps,
    before conduction has spread it) is ``(1/omega - 1/2) u . Z`` and only a few per cent
    off the ``Pr = 1`` one, where the shipped correction was off by a factor of two.
    """

    def heating(pr: float) -> tuple[float, float]:
        steps = 12
        solver = periodic_solver("bgk/bgk", steps, prandtl=pr)
        velocity = torch.zeros(1, 2, N_X, N_Y, dtype=torch.float64)
        velocity[0, 1] = wave(0.05)
        observables = {
            "density": uniform(1.0),
            "velocity": velocity,
            "temperature": uniform(T0),
        }
        results = rollout_from_observables(solver, observables, steps=steps)
        rise = (results["temperature"][0, 0] - T0).mean(dim=-1)[-1]
        cos_2k = torch.cos(2 * K * torch.arange(N_X, dtype=torch.float64))
        return float(rise.mean()), float(2.0 / N_X * torch.dot(rise, cos_2k))

    mean, profile = heating(prandtl)
    mean_ref, profile_ref = heating(1.0)

    assert mean == pytest.approx(mean_ref, rel=1e-3)
    assert profile == pytest.approx(profile_ref, rel=0.1)


@pytest.mark.parametrize("collision", COLLISIONS)
def test_mass_momentum_and_energy_are_conserved_whatever_the_collision(
    collision: str,
) -> None:
    steps = 40
    solver = periodic_solver(collision, steps)
    solver = kinetic_solver_of(solver)
    generator = torch.Generator().manual_seed(5)
    observables = {
        "density": 1.0
        + 0.05 * torch.rand(1, 1, N_X, N_Y, generator=generator, dtype=torch.float64),
        "velocity": 0.05
        * torch.randn(1, 2, N_X, N_Y, generator=generator, dtype=torch.float64),
        "temperature": T0
        + 0.02 * torch.rand(1, 1, N_X, N_Y, generator=generator, dtype=torch.float64),
    }
    physics = solver.physics
    assert isinstance(physics, CompressibleFluids)
    gamma = float(physics.physics_parameters.specific_heat_ratio)

    results = rollout_from_observables(solver, observables, steps=steps)

    rho, u, T = (
        results["density"][0, 0],
        results["velocity"][0],
        results["temperature"][0, 0],
    )
    cells = (-2, -1)
    conserved = {
        "mass": (rho.sum(dim=cells), rho.sum(dim=cells)),
        "momentum": ((rho * u).sum(dim=cells), (rho * u.abs()).sum(dim=cells)),
        "energy": (
            (rho * (T / (gamma - 1.0) + 0.5 * (u**2).sum(dim=0))).sum(dim=cells),
            rho.sum(dim=cells),
        ),
    }
    for name, (total, scale) in conserved.items():
        drift = (total - total[..., :1]).abs().max() / scale.max()
        assert float(drift) < 1e-10, f"{collision}: {name} drifts by {float(drift):.2e}"


@pytest.mark.parametrize("collision", COLLISIONS)
def test_one_collide_leaves_the_relaxation_times_the_physics_implies(
    collision: str,
) -> None:
    solver = periodic_solver(collision, 2)
    solver = kinetic_solver_of(solver)
    generator = torch.Generator().manual_seed(11)
    shape = (1, 1, N_X, N_Y)
    observables = {
        "density": 1.0 + 0.5 * torch.rand(shape, generator=generator).double(),
        "velocity": 0.3 * torch.randn(1, 2, N_X, N_Y, generator=generator).double(),
        "temperature": 0.2 + 0.1 * torch.rand(shape, generator=generator).double(),
    }
    with torch.no_grad(), solver_units(solver):
        fields = solver.make_fields(observables=observables, units="lattice")
        fields = solver.seed_populations_from_observables(fields)
        for label in ("F", "G"):
            fields.dists[label] = fields.dists[label] * (
                1.0
                + 0.5
                * torch.rand(
                    fields.dists[label].shape, generator=generator, dtype=torch.float64
                )
            )
        before = {label: fields.dists[label].clone() for label in ("F", "G")}
        fields = solver.collide(fields)

    tau = fields.mesoscopic["time_scale"]
    applied = fields.mesoscopic["momentum_time_scale"]
    if collision == "entropic/numeric/piecewise":
        scale = fields.mesoscopic["stability_scale"]
        torch.testing.assert_close(applied, 2 * tau / scale, rtol=1e-14, atol=0.0)
        assert not torch.allclose(applied, tau), "the stabilizer never intervened"
    else:
        torch.testing.assert_close(applied, tau, rtol=0.0, atol=0.0)
    physics = solver.physics
    assert isinstance(physics, CompressibleFluids)
    prandtl = float(physics.physics_parameters.prandtl)
    thermal_time_scale = fields.mesoscopic["thermal_time_scale"]
    torch.testing.assert_close(
        thermal_time_scale, 0.5 + (applied - 0.5) / prandtl, rtol=1e-14, atol=0.0
    )
    velocities = solver.lattice.velocities
    density, velocity = observables["density"], observables["velocity"]
    temperature = observables["temperature"]

    def flux(population: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bq...,qd->bd...", population, velocities)

    pressure_tensor = torch.einsum(
        "nq...,qa,qb->nab...", before["F"], velocities, velocities
    )
    equilibrium_tensor = torch.einsum(
        "bi...,bj...->bij...", velocity, density * velocity
    )
    equilibrium_tensor.diagonal(dim1=1, dim2=2).add_(
        (density * temperature).movedim(1, -1)
    )
    stress = pressure_tensor - equilibrium_tensor
    for axis in range(2):
        v = velocity[:, axis : axis + 1]
        anomaly = density * v * (1.0 - 3.0 * temperature - v**2)
        stress[:, axis, axis] += (
            0.25
            * (
                torch.roll(anomaly, -1, dims=2 + axis)
                - torch.roll(anomaly, 1, dims=2 + axis)
            )[:, 0]
        )
    viscous_work = 2 * torch.einsum("bij...,bj...->bi...", stress, velocity)
    equilibrium_flux = flux(fields.dists["Geq"])
    excess = flux(before["G"]) - equilibrium_flux
    assert float(excess.abs().max()) > 1e-3, "no heat flux to relax"
    assert float(viscous_work.abs().max()) > 1e-3, "no viscous work in the flux"
    thermal = temperature
    energy = physics.physics_parameters.Cv * temperature + 0.5 * (velocity**2).sum(
        1, keepdim=True
    )
    flow = torch.einsum("ba...,bc...->bac...", velocity, velocity)
    identity = torch.eye(2, dtype=torch.float64).view(1, 2, 2, 1, 1)
    gas_flux_tensor = (
        2.0
        * density.unsqueeze(1)
        * (
            (energy + thermal).unsqueeze(1) * (flow + thermal.unsqueeze(1) * identity)
            + thermal.unsqueeze(1) * flow
        )
    )
    carried_flux_tensor = torch.einsum(
        "bq...,qa,qc->bac...", fields.dists["Geq"], velocities, velocities
    )
    defect = gas_flux_tensor - carried_flux_tensor
    defect_divergence = torch.stack(
        [
            0.5
            * (
                torch.roll(defect[:, axis], -1, dims=2 + axis)
                - torch.roll(defect[:, axis], 1, dims=2 + axis)
            )
            for axis in range(2)
        ]
    ).sum(dim=0)
    assert float(defect_divergence.abs().max()) > 1e-3, "no conduction to restore"
    expected = (
        (1.0 - 1.0 / thermal_time_scale) * excess
        - (1.0 / applied - 1.0 / thermal_time_scale) * viscous_work
        - (1.0 - 0.5 / thermal_time_scale) * defect_divergence
    )
    torch.testing.assert_close(
        flux(fields.dists["G_collided"]) - equilibrium_flux,
        expected,
        rtol=1e-12,
        atol=1e-13,
    )


def test_the_heat_flux_correction_adds_no_energy_on_a_shifted_lattice() -> None:
    """
    The correction carries a flux and no mass, in the lab frame whatever the shift:

    projected on the shifted velocities it would add ``s . q / T`` of energy per cell.
    """
    run_cfg = compose_case(
        CASE_SOD_SUBSONIC,
        [
            "collision@case.collision=bgk/bgk",
            "~case.collision.scales",
        ],
    )
    apply_periodic_box(run_cfg, (N_X, N_Y), steps=2)
    run_cfg.case.lattice.shifts = [0.3, 0.1]
    solver, _ = build_solver(run_cfg)
    solver = kinetic_solver_of(solver)
    generator = torch.Generator().manual_seed(3)
    shape = (1, 1, N_X, N_Y)
    observables = {
        "density": 1.0 + 0.2 * torch.rand(shape, generator=generator).double(),
        "velocity": 0.2 * torch.randn(1, 2, N_X, N_Y, generator=generator).double(),
        "temperature": 0.3 + 0.1 * torch.rand(shape, generator=generator).double(),
    }
    with torch.no_grad(), solver_units(solver):
        fields = solver.make_fields(observables=observables, units="lattice")
        fields = solver.seed_populations_from_observables(fields)
        fields.dists["G"] = fields.dists["Geq"] * (
            1.0
            + 0.3
            * torch.rand(
                fields.dists["G"].shape, generator=generator, dtype=torch.float64
            )
        )
        fields.dists["G"] = fields.dists["G"] * (
            fields.dists["Geq"].sum(dim=1, keepdim=True)
            / fields.dists["G"].sum(dim=1, keepdim=True)
        )
        physics = solver.physics
        assert isinstance(physics, CompressibleFluids)
        excess = physics.corrections.heat_flux_excess(fields)

    assert float(excess.abs().max()) > 1e-3, "no heat flux to correct"
    assert float(excess.sum(dim=1).abs().max()) < 1e-13
