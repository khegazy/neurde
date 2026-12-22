# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/physics_schemes/mhd`: the relaxation times follow the lattice temperature, and a
transverse magnetic mode decays at the requested resistivity, and the physics runs in
three dimensions as in two.

Several physics historically wrote ``3.0 * nu + 0.5``, which silently assumes the D2Q9
lattice temperature theta_0 = 1/3. neurde ships lattices where that is false (D1Q4 and the
D2Q16 tensor product have theta_0 = 1), so on those the constant was wrong, not merely
non-general. tau = 1/2 + nu / theta_0 on any lattice.

The resistivity is Dellar's DISCRETE relation ``eta = Theta (tau - 1/2)`` ([@Dellar2002, Eqs. 56-57];
[@Dellar2024, Eq. 24]; Henon shift [@Henon1987]). A transverse magnetic mode
``B_y(x) = B0 sin(kx)`` on a fluid at rest decays by pure resistive diffusion,
``A(t) = A(0) exp(-eta k^2 t)``, so the measured eta must equal the requested one. If the
code implemented the CONTINUOUS relation ``eta = Theta tau`` instead, the realized
resistivity would shift by Theta/2 ~ 0.167, two orders of magnitude above the 2%
tolerance. The Lorentz force and magnetic pressure are O(B0^2), so with B0 = 1e-3 the
fluid stays at rest and the induction equation is linear diffusion.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.config.common.discretization import resolve_discretization
from neurde.config.physics.mhd import MhdParameters
from neurde.physics_schemes.mhd.physics import MHD
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from neurde.solver.lbm.solver import LBMSolver
from tests.support.cases import (
    CASE_MHD_ORSZAG,
    SI_DENSITY,
    SI_LENGTH,
    SI_TIME,
    apply_periodic_box,
    apply_unit_system,
    compose_case,
    parameters_of,
)
from tests.support.contexts import patch_parameter
from tests.support.fields import observable_fields
from tests.support.physics import lattice, physics_for
from tests.support.relaxation import lattice_time_scales
from tests.support.solvers import (
    build_solver,
    fresh_solver_for,
    rollout_from_case_initialize,
    rollout_from_observables,
    solver_default_dtype,
    solver_units,
)
from tests.support.unit_cases import anchor_factors

NU, ETA = 0.05, 0.02


@pytest.mark.parametrize(("name", "theta_0"), [("D2Q9", 1.0 / 3.0), ("D2Q16", 1.0)])
def test_mhd_relaxation_times_follow_the_lattice_temperature(
    name: str, theta_0: float
) -> None:
    """
    ``tau_F = 1/2 + nu/theta_0`` and ``tau_G = 1/2 + eta/theta_mag`` on both lattices
    (theta_mag == theta_0 in neurde's MHD: [@Dellar2002, Eq. 46], magnetic D2Q5).

    On D2Q16 the historical ``3.0 nu + 0.5`` would be off by a factor of 3 in the
    transport coefficient.
    """
    velocity_set = lattice(name)
    assert velocity_set.reference_temperature == pytest.approx(theta_0)

    physics = physics_for(
        MHD,
        {
            "mach": 0.1,
            "kinematic_viscosity": NU,
            "magnetic_resistivity": ETA,
            "reference": {"density": 1.0},
        },
        velocity_set=velocity_set,
        grid=(16, 16),
    )

    times = physics.viscous_times(
        observable_fields().observables,
        dt=torch.tensor(1.0, dtype=torch.float64),
        node_variance=torch.tensor(theta_0, dtype=torch.float64),
    )
    assert float(times["F"]) == pytest.approx(NU / theta_0, rel=1e-14)
    assert float(times["Gmag"]) == pytest.approx(ETA / theta_0, rel=1e-14)

    # the lattice step reads the same two times, one per population
    scales = lattice_time_scales(physics, observable_fields().observables)
    assert set(scales) == {"F", "Gmag"}
    assert float(scales["F"]) == pytest.approx(0.5 + NU / theta_0, rel=1e-13)
    assert float(scales["Gmag"]) == pytest.approx(0.5 + ETA / theta_0, rel=1e-13)


def test_a_viscosity_reaches_both_relaxation_times_with_nothing_to_refresh() -> None:
    """Neither the viscous nor the resistive time is kept: a viscosity set (here the
    Reynolds number the case states, halved) is read by the next call, and the resistivity
    follows from it and ``prandtl_m``, so both times double."""
    solver = fresh_solver_for(
        "testing/minimal_mhd", "case.physics.parameters.prandtl_m=2.0"
    )
    physics = kinetic_solver_of(solver).physics
    assert isinstance(physics, MHD)

    with solver_units(solver):
        before = physics.viscous_times(
            observable_fields().observables, **physics.lattice_step()
        )
        patch_parameter(solver.context, ("viscosity_quantity",), 64.0)
        after = physics.viscous_times(
            observable_fields().observables, **physics.lattice_step()
        )

    assert float(before["F"]) != float(before["Gmag"])
    for label in ("F", "Gmag"):
        assert float(after[label]) == pytest.approx(
            2.0 * float(before[label]), rel=1e-12
        )


def _mhd_solver_stating(system: str, viscosity: float) -> BaseSolver:
    """``minimal_mhd`` with a kinematic viscosity (``prandtl_m`` 2) written in
    *system*."""
    run_cfg = compose_case(
        "testing/minimal_mhd",
        [
            "~case.physics.parameters.reynolds",
            f"+case.physics.parameters.kinematic_viscosity={viscosity!r}",
            "case.physics.parameters.prandtl_m=2.0",
        ],
    )
    if system != "lattice":
        run_cfg.case.discretization.spatial.set_resolution(SI_LENGTH)
        run_cfg.case.discretization.temporal.set_resolution(SI_TIME)
        apply_unit_system(run_cfg, system=system, density=SI_DENSITY)
    return build_solver(run_cfg)[0]


def test_a_physical_mhd_case_relaxes_at_its_lattice_times_from_the_build() -> None:
    """The grid pass read the parameters of the case's units at build, so a physical-unit
    case held a viscosity and a resistivity in them until its first rollout: the times
    of the solver's, outside a bracket too, are the lattice twin's."""
    nu_lattice = 0.05
    factor = anchor_factors("SI", 2)["kinematic_viscosity"]
    assert factor != 1.0
    physics = [
        kinetic_solver_of(_mhd_solver_stating(system, viscosity)).physics
        for system, viscosity in (
            ("lattice", nu_lattice),
            ("SI", nu_lattice * factor),
        )
    ]
    lattice_physics, physical = physics
    assert isinstance(lattice_physics, MHD)
    assert isinstance(physical, MHD)
    step = {
        "dt": torch.tensor(1.0, dtype=torch.float64),
        "node_variance": torch.tensor(
            lattice_physics.lattice.reference_temperature, dtype=torch.float64
        ),
    }

    lattice_times = lattice_physics.viscous_times({}, **step)
    physical_times = physical.viscous_times({}, **step)

    for label in ("F", "Gmag"):
        torch.testing.assert_close(
            physical_times[label], lattice_times[label], rtol=1e-12, atol=0.0
        )
    torch.testing.assert_close(
        physical.require_kinematic_viscosity_lattice(),
        lattice_physics.require_kinematic_viscosity_lattice(),
        rtol=1e-12,
        atol=0.0,
    )


@pytest.mark.parametrize("collision", ["bgk/bgk", "mrt/mrt", "mrt/regularized"])
def test_magnetic_mode_decay_recovers_resistivity(collision: str) -> None:
    """Under every collision that relaxes the vector population ``Gmag`` one component
    at a time: the first-moment modes carry the resistivity at ``tau_G``, and the modes
    above them (relaxed at their own rates, or projected out) do not move it."""
    n_x, n_y, n_steps = 32, 4, 90
    eta = 0.1  # requested lattice resistivity -> tau_G = 3 eta + 1/2 = 0.8
    nu = 0.05  # fluid viscosity (irrelevant to the magnetic decay at u ~ 0)
    b0 = 1e-3
    k = 2.0 * math.pi / n_x

    run_cfg = compose_case(CASE_MHD_ORSZAG, [f"collision@case.collision={collision}"])
    apply_periodic_box(run_cfg, (n_x, n_y), steps=n_steps)
    parameters = parameters_of(run_cfg, MhdParameters)
    # Pin the transport coefficients directly (exactly one of each pair).
    parameters.reynolds = None
    parameters.kinematic_viscosity = nu
    parameters.prandtl_m = None
    parameters.magnetic_resistivity = eta
    solver, _ = build_solver(run_cfg)

    # Fluid at rest, uniform density; transverse magnetic sine mode B_y(x), with
    # div(B) = d/dy B_y = 0 exactly (mirrors simulations/mhd/initialize.py).
    x = torch.arange(n_x, dtype=torch.float64)
    magnetic = torch.zeros(1, 2, n_x, n_y, dtype=torch.float64)
    magnetic[0, 1] = (b0 * torch.sin(k * x)).unsqueeze(-1).expand(n_x, n_y)
    observables = {
        "density": torch.ones(1, 1, n_x, n_y, dtype=torch.float64),
        "velocity": torch.zeros(1, 2, n_x, n_y, dtype=torch.float64),
        "magnetic_field": magnetic,
    }
    results = rollout_from_observables(solver, observables, steps=n_steps)

    b_y = results["magnetic_field"][0, 1]  # (T, n_x, n_y); step s -> index s-1
    sin_k = torch.sin(k * x)

    def sine_amplitude(step: int) -> float:
        return float(2.0 / n_x * torch.dot(b_y[step - 1].mean(dim=-1), sin_k))

    # Fit between two late times so the initial equilibrium transient (~tau steps)
    # has died out.
    t1, t2 = 30, 90
    a1, a2 = sine_amplitude(t1), sine_amplitude(t2)
    assert a1 > 0.0 and a2 > 0.0, "magnetic mode lost sign: not pure decay"
    measured = -math.log(a2 / a1) / (k**2 * (t2 - t1))
    assert measured == pytest.approx(eta, rel=0.02), (
        f"measured eta {measured:.6g} vs requested {eta:.6g} "
        f"(tau_G = {3.0 * eta + 0.5}); a Henon-shift error would move eta by ~{1 / 6:.3g}"
    )
    u_max = float(results["velocity"][0, :, -1].abs().max())
    assert u_max < 10.0 * b0**2, f"fluid picked up |u| = {u_max:.3g}"


def test_a_run_that_does_not_depend_on_z_is_the_two_dimensional_run() -> None:
    """
    The z-marginal of D3Q27 is D2Q9, so a flow with ``u_z = B_z = 0`` that is uniform in
    ``z`` is the two-dimensional run to roundoff: the stepping, the streaming of
    ``Gmag`` per component and the magnetic stress agree in the two dimensions.

    The stress carries ``-cs^2 tr(Pi)`` in three (it is zero in two), which the marginal
    over ``z`` of ``w (|B|^2 |c|^2 / 2 - (c.B)^2 - cs^2 tr Pi)`` needs to equal the two
    dimensional form: without it the three-dimensional run drifts in density at once.
    """
    n, n_z, steps = 12, 4, 20
    x = torch.arange(n, dtype=torch.float64) / n
    X, Y = torch.meshgrid(x, x, indexing="ij")
    velocity = 0.02 * torch.stack(
        [-torch.sin(2 * math.pi * Y), torch.sin(2 * math.pi * X)]
    )
    field = 0.02 * torch.stack(
        [-torch.sin(2 * math.pi * Y), torch.sin(4 * math.pi * X)]
    )
    density = 1.0 + 0.01 * torch.cos(2 * math.pi * X) * torch.cos(2 * math.pi * Y)
    record = ["density", "velocity", "magnetic_field"]

    plane = fresh_solver_for(
        "testing/minimal_mhd", f"case.discretization.spatial.grid=[{n},{n}]"
    )
    box = fresh_solver_for(
        "testing/minimal_mhd",
        f"case.discretization.spatial.grid=[{n},{n},{n_z}]",
        "case.lattice.type=D3Q27",
        "case.lattice.shifts=[0.0,0.0,0.0]",
        "++case.boundary_conditions.Periodic.axes=[x,y,z]",
    )

    def along_z(field_2d: torch.Tensor) -> torch.Tensor:
        return field_2d.unsqueeze(-1).expand(*field_2d.shape, n_z)

    zero = torch.zeros(1, n, n, n_z, dtype=torch.float64)
    in_plane = rollout_from_observables(
        plane,
        {
            "density": density[None, None],
            "velocity": velocity[None],
            "magnetic_field": field[None],
        },
        steps=steps,
        record_observables=record,
        equilibrium_start=True,
    )
    in_box = rollout_from_observables(
        box,
        {
            "density": along_z(density)[None, None],
            "velocity": torch.cat([along_z(velocity), zero])[None],
            "magnetic_field": torch.cat([along_z(field), zero])[None],
        },
        steps=steps,
        record_observables=record,
        equilibrium_start=True,
    )

    for name in record:
        seen = in_box[name][:, : in_plane[name].shape[1]]
        for k in range(n_z):
            torch.testing.assert_close(
                seen[..., k],
                in_plane[name],
                rtol=0.0,
                atol=1e-13,
                msg=lambda m: f"{name}: {m}",
            )
    torch.testing.assert_close(
        in_box["velocity"][:, 2], torch.zeros_like(in_box["velocity"][:, 2])
    )
    torch.testing.assert_close(
        in_box["magnetic_field"][:, 2], torch.zeros_like(in_box["magnetic_field"][:, 2])
    )


def test_the_three_dimensional_vortex_conserves_mass_and_the_mean_field() -> None:
    """
    From its own initializer the vortex keeps the mean density and the mean field.

    The vortex is that of [@Mininni2006]. It keeps the mean density and the mean of each
    component of ``B`` (the sum of ``Gmag`` over the lattice and the box moves only by
    what streams across, which is nothing in a periodic box), and stays finite.
    """
    grid = "case.discretization.spatial.grid=[12,12,12]"
    run_cfg = compose_case("mhd/vortex_3d", [grid])
    solver = fresh_solver_for("mhd/vortex_3d", grid)
    discretization = resolve_discretization(run_cfg.case.discretization)

    _, observed = rollout_from_case_initialize(
        solver, run_cfg, discretization, steps=20
    )

    density, field = observed["density"], observed["magnetic_field"]
    assert torch.isfinite(field).all()
    mass = density.sum(dim=(3, 4, 5))
    torch.testing.assert_close(mass, mass[:, :, :1].expand_as(mass), rtol=1e-13, atol=0)
    mean_field = field.sum(dim=(3, 4, 5))
    assert mean_field.abs().max() < 1e-12
    assert field.abs().max() > 1e-3, "the vortex carries a field"


def test_each_magnetic_component_relaxes_at_the_resistive_rate() -> None:
    """``Gmag`` is collided as ``D`` scalar populations, each toward its own equilibrium
    at ``tau_G`` (``F`` at ``tau_F``), and the scratch the split uses is gone after."""
    grid = 6
    solver = fresh_solver_for(
        "testing/minimal_mhd",
        f"case.discretization.spatial.grid=[{grid},{grid}]",
        "case.physics.parameters.prandtl_m=2.0",
    )
    solver = kinetic_solver_of(solver)
    assert isinstance(solver, LBMSolver)
    generator = torch.Generator().manual_seed(5)
    physics = solver.physics
    assert isinstance(physics, MHD)
    with solver_units(solver):
        times = physics.viscous_times(
            observable_fields().observables, **physics.lattice_step()
        )
    assert times["F"] != times["Gmag"], "the two relaxation times must differ"

    def noise(*shape: int) -> torch.Tensor:
        return 0.05 * torch.randn(shape, generator=generator).double()

    with torch.no_grad(), solver_default_dtype(solver):
        fields = solver.make_fields(
            observables={
                "density": 1.0 + noise(1, 1, grid, grid),
                "velocity": noise(1, 2, grid, grid),
                "magnetic_field": noise(1, 2, grid, grid),
                "temperature": torch.full(
                    (1, 1, grid, grid), solver.lattice.reference_temperature
                ).double(),
            },
            units="lattice",
        )
        dists = solver.compute_equilibrium_populations(fields).dists
        before = {
            label: dists[f"{label}eq"] + noise(*dists[f"{label}eq"].shape) / 20
            for label in ("F", "Gmag")
        }
        dists["F"], dists["Gmag"] = before["F"], before["Gmag"]
        fields = solver.collide(fields)

    for label, tau in (("F", 0.5 + times["F"]), ("Gmag", 0.5 + times["Gmag"])):
        expected = before[label] + (dists[f"{label}eq"] - before[label]) / tau
        torch.testing.assert_close(
            dists[f"{label}_collided"], expected, rtol=1e-13, atol=1e-15
        )
    assert not [name for name in dists if "_alpha" in name]


def test_a_collision_that_needs_a_mass_like_population_is_refused_for_a_field() -> None:
    """The central moments are about ``sum F c / sum F``; the zeroth moment of a
    magnetic component crosses zero, so there is no such velocity (the run went non-
    finite)."""
    with pytest.raises(ValueError, match="vector population"):
        fresh_solver_for(
            "testing/minimal_mhd", "collision@case.collision=mrt/recursive_regularized"
        )


@pytest.mark.parametrize(
    "leaves",
    [("viscosity_quantity",), ("resistivity_quantity",)],
    ids=["negative_viscosity", "negative_resistivity"],
)
def test_a_negative_viscosity_or_resistivity_stays_finite(
    leaves: tuple[str, ...],
) -> None:
    """
    Set below zero after compose, the viscous time of ``F`` and the resistive time of
    ``Gmag`` are kept at the lattice's validity floor where they are read: 200 steps
    stay finite, where the unfloored ``tau < 1/2`` went non-finite within about 80.

    ``resistivity_quantity`` is the magnetic Prandtl number, so a negative one sets
    ``eta = nu / Pm`` below zero with the viscosity left alone.
    """
    run_cfg = compose_case("testing/minimal_mhd")
    solver, discretization = build_solver(run_cfg)
    for leaf in leaves:
        patch_parameter(solver.context, (leaf,), -2.0)

    _, recorded = rollout_from_case_initialize(
        solver, run_cfg, discretization, steps=200
    )

    assert recorded["density"].shape[2] == 200
    for name in ("density", "velocity", "magnetic_field"):
        assert bool(torch.isfinite(recorded[name]).all()), name
