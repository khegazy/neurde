# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Grid-source staging on the finite-volume step scratch
(`neurde/solver/finite_volume/forcing/staging.py`)."""

from __future__ import annotations

import pytest
import torch
from neurde.fields import Fields
from neurde.forcing.energy_population import energy_population_source
from neurde.kinetic.contracts import GradPopulationContract
from neurde.physics_schemes.common.capabilities import GasThermodynamics
from neurde.solver.finite_volume.forcing.sources.momentum import (
    momentum_population_source,
)
from neurde.solver.finite_volume.forcing.staging import finish_trapezoid_corrector
from neurde.solver.finite_volume.physics.compressible_fluids import (
    ENERGY_POPULATION_FACTOR,
)
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from neurde.solver.finite_volume.step.step_scratch import StepScratch
from tests.support.assertions import narrow, present
from tests.support.cases import compose_case
from tests.support.fields import initial_fields, uniform_fields
from tests.support.finite_volume_solver import (
    finite_volume_solver,
    force_corrector_backup,
    invoke_step,
    prepare_trial_dt,
    stage_momentum_grid_sources,
    uniform_energy_forcing_overrides,
)
from tests.support.forcing_audit import (
    discrete_population_moments,
    max_abs,
    node_velocities,
)
from tests.support.forcing_probe import apply_conservative_observable_sources
from tests.support.solvers import build_finite_volume, fresh_solver_for


def _constant(centering: str) -> tuple[str, ...]:
    return (
        GRID_6X6,
        "+case.physics.forcing_term={type: constant, force: [0.15, 0.0], "
        f"force_centering: {centering}}}",
    )


def _velocity_law(centering: str) -> tuple[str, ...]:
    """A momentum force proportional to the velocity fluctuation (a real linear law)."""
    return (
        GRID_6X6,
        "+case.physics.forcing_term={type: linear, rate: 0.5, solenoidal: false, "
        f"force_centering: {centering}}}",
    )


def _shearing(overrides: tuple[str, ...]) -> tuple[FiniteVolumeSolver, Fields]:
    """A fresh finite-volume solver and a uniform carrier whose velocity varies along x."""
    solver = fresh_solver_for(CASE, *overrides)
    solver = finite_volume_solver(solver)
    fields = uniform_fields(solver)
    shape = fields.observables["velocity"].shape
    ramp = torch.linspace(0.0, 0.4, shape[2], dtype=torch.float64).view(1, 1, -1, 1)
    velocity = torch.zeros(shape, dtype=torch.float64)
    velocity[:, 0] = ramp[:, 0]
    fields.observables["velocity"] = velocity
    prepare_trial_dt(solver, fields)
    return solver, fields


def _staged_source(overrides: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    solver, fields = _shearing(overrides)
    assert solver.force_applicator.stage(fields)
    scratch = solver.work.scratch
    assert (
        present(scratch).grid_sf is not None
        and present(scratch).grid_acceleration is not None
    )
    return present(present(scratch).grid_sf).clone(), present(
        present(scratch).grid_acceleration
    ).clone()


def test_trapezoid_corrector_constant_force_matches_explicit_step() -> None:
    """Frozen F ⇒ S^{n+1}=S^n ⇒ corrector second pass matches explicit."""
    from tests.support.cases import compose_case
    from tests.support.fields import initial_fields
    from tests.support.finite_volume_solver import (
        finite_volume_solver,
        invoke_step,
        prepare_trial_dt,
        uniform_energy_forcing_overrides,
    )
    from tests.support.solvers import build_finite_volume

    def _one_step_de(centering: str) -> float:
        run_cfg = compose_case(
            "testing/finite_volume_2d_uniform",
            [
                "case.discretization.spatial.grid=[6,6]",
                *uniform_energy_forcing_overrides(0.03, centering=centering),
            ],
        )
        solver = build_finite_volume(run_cfg)
        solver = finite_volume_solver(solver)
        assert solver.force_centering == centering
        fields = initial_fields(run_cfg, solver)
        prepare_trial_dt(solver, fields)
        e0 = (
            narrow(solver.physics, GasThermodynamics)
            .get_specific_energy(
                fields.observables["velocity"],
                fields.observables["temperature"],
            )
            .mean()
        )
        fields, ok = invoke_step(solver, fields)
        assert ok
        e1 = (
            narrow(solver.physics, GasThermodynamics)
            .get_specific_energy(
                fields.observables["velocity"],
                fields.observables["temperature"],
            )
            .mean()
        )
        return float((e1 - e0).item())

    de_ex = _one_step_de("explicit")
    de_corr = _one_step_de("trapezoid_corrector")
    assert de_corr == pytest.approx(de_ex, rel=1e-5, abs=1e-12)


def test_constant_force_trapezoid_matches_explicit_momentum() -> None:
    """Frozen F ⇒ S^{n+1}=S^n ⇒ trapezoid collapses to explicit."""
    sf_explicit, g_explicit = _staged_source(_constant("explicit"))

    sf_trapezoid, g_trapezoid = _staged_source(_constant("trapezoid"))

    torch.testing.assert_close(sf_trapezoid, sf_explicit, rtol=0.0, atol=1e-14)
    torch.testing.assert_close(g_trapezoid, g_explicit, rtol=0.0, atol=1e-14)


def test_velocity_dependent_force_trapezoid_differs_from_explicit() -> None:
    """Predictor sample at u+dt*G changes F∝u and therefore staged S."""
    sf_ex, g_ex = _staged_source(_velocity_law("explicit"))

    sf_trap, g_trap = _staged_source(_velocity_law("trapezoid"))

    assert not torch.allclose(sf_trap, sf_ex, rtol=0.0, atol=0.0)
    assert float(g_trap.abs().mean()) > float(g_ex.abs().mean())


def test_trapezoid_corrector_stages_pending_sn() -> None:
    solver, fields = _shearing(_constant("trapezoid_corrector"))

    assert solver.force_applicator.stage(fields)

    scratch = solver.work.scratch
    assert present(scratch).force_corrector_pending
    assert present(scratch).force_sf_n is not None
    assert present(scratch).grid_sf is not None
    torch.testing.assert_close(present(scratch).force_sf_n, present(scratch).grid_sf)
    assert force_corrector_backup(solver) is not None


def test_trapezoid_corrector_velocity_law_differs_from_predictor() -> None:
    """Corrector S^{n+1} uses post-step observables, not the Euler predictor."""
    solver, fields = _shearing(_velocity_law("trapezoid_corrector"))
    assert solver.force_applicator.stage(fields)
    sf_n = present(present(solver.work.scratch).grid_sf).clone()
    assert present(solver.work.scratch).force_corrector_pending

    # Pretend predictor finalize advanced velocity (larger |u| ⇒ larger F∝u).
    fields.observables["velocity"] = fields.observables["velocity"] * 1.5
    finish_trapezoid_corrector(solver, fields)

    scratch = solver.work.scratch
    assert not present(scratch).force_corrector_pending
    assert present(scratch).grid_sf is not None
    assert not torch.allclose(
        present(present(scratch).grid_sf), sf_n, rtol=0.0, atol=0.0
    )
    # Averaged |S| sits between S^n and a pure end-sample (larger than S^n).
    assert float(present(present(scratch).grid_sf).abs().mean()) > float(
        sf_n.abs().mean()
    )


CASE = "testing/finite_volume_2d_uniform"


GRID_6X6 = "case.discretization.spatial.grid=[6,6]"


FORCED_SOD = "sod/default"


def _energy_only_staging(stage) -> tuple[StepScratch, torch.Tensor, torch.Tensor]:
    """Stage a uniform energy source with *stage* on a fresh finite-volume solver at rest."""
    solver = fresh_solver_for("testing/finite_volume_2d_uniform")
    solver = finite_volume_solver(solver)
    fields = uniform_fields(solver)
    temperature = fields.observables["temperature"].clone()
    energy = torch.full_like(fields.observables["density"], 0.03)
    assert stage(solver, fields, {"energy": energy}, dt=0.05)
    return present(solver.work.scratch), fields.observables["temperature"], temperature


def test_momentum_stages_sg_for_forcing_term_energy_only() -> None:
    scratch, after, before = _energy_only_staging(stage_momentum_grid_sources)

    assert scratch.grid_sg is not None
    torch.testing.assert_close(after, before)


def _forced_box(*, rate: float):
    """The 6x6 periodic box with an energy source: its solver and initial state."""
    run_cfg = compose_case(
        "testing/finite_volume_2d_uniform",
        [
            "case.discretization.spatial.grid=[6,6]",
            *uniform_energy_forcing_overrides(rate),
        ],
    )
    solver = build_finite_volume(run_cfg)
    return finite_volume_solver(solver), initial_fields(run_cfg, solver)


def _mean_specific_energy(solver, fields) -> torch.Tensor:
    physics = solver.physics
    obs = fields.observables
    return physics.get_specific_energy(obs["velocity"], obs["temperature"]).mean()


def _continuum_de_bump(solver, fields, *, rate: float) -> float:
    dt = float(solver.work.require_dt())
    physics = solver.physics
    obs = fields.observables
    probe = {
        "velocity": obs["velocity"].clone(),
        "density": obs["density"].clone(),
        "temperature": obs["temperature"].clone(),
    }
    apply_conservative_observable_sources(
        probe,
        physics=physics,
        dt=dt,
        energy=torch.full_like(obs["density"], rate),
    )
    e0 = physics.get_specific_energy(obs["velocity"], obs["temperature"]).mean()
    e1 = physics.get_specific_energy(probe["velocity"], probe["temperature"]).mean()
    return float((e1 - e0).item())


def _one_step_mean_de(*, rate: float) -> float:
    solver, fields = _forced_box(rate=rate)
    prepare_trial_dt(solver, fields)
    e0 = _mean_specific_energy(solver, fields)
    fields, ok = invoke_step(solver, fields)
    assert ok
    return float((_mean_specific_energy(solver, fields) - e0).item())


def test_the_population_path_matches_continuum_de_per_step() -> None:
    """Population path: ``de = (dt/rho) S`` of the continuum energy source."""
    rate = 0.04
    solver, fields = _forced_box(rate=rate)
    prepare_trial_dt(solver, fields)
    target = _continuum_de_bump(solver, fields, rate=rate)
    assert _one_step_mean_de(rate=rate) == pytest.approx(target, rel=1e-5, abs=1e-12)


DT = 0.05


def _momentum(shape: torch.Size) -> torch.Tensor:
    force = torch.zeros(1, 2, *shape[2:], dtype=torch.float64)
    force[:, 0] = 0.2
    return force


def test_stage_momentum_builds_the_f_force_from_the_equilibrium_at_the_cell_observables() -> (
    None
):
    """The momentum force on ``f`` is ``momentum_population_source`` of the cell's
    ``f^eq``: the equilibrium of the cell's own density, not a stale or scaled one."""
    solver = fresh_solver_for(CASE)
    solver = finite_volume_solver(solver)
    fields = uniform_fields(solver)
    observables = fields.observables
    assert solver.physics is not None

    stage_momentum_grid_sources(
        solver,
        fields,
        {"momentum": _momentum(observables["density"].shape)},
        dt=DT,
    )

    scratch = solver.work.scratch
    assert isinstance(scratch, StepScratch)
    assert scratch.grid_sf is not None
    assert scratch.grid_acceleration is not None
    expected = momentum_population_source(
        peculiar=solver.kinetics.relative_velocities(
            observables["velocity"], observables["temperature"]
        ),
        acceleration=scratch.grid_acceleration,
        feq=solver.kinetics.equilibrium_populations(observables)["ft"],
        temperature=observables["temperature"],
        r_specific=solver.kinetics.gas_constant,
    )
    torch.testing.assert_close(scratch.grid_sf, expected, rtol=1e-12, atol=0.0)


def _staged(stage, solver_host_case: str = "ibm/cylinder_finite_volume"):
    """Run *stage* on a fresh finite-volume cylinder solver over its uniform state."""
    solver = fresh_solver_for(solver_host_case)
    solver = finite_volume_solver(solver)
    fields = uniform_fields(solver)
    shape = fields.observables["density"].shape
    momentum = torch.zeros(1, 2, *shape[2:], dtype=torch.float64)
    momentum[:, 0] = 0.08
    energy = torch.full(shape, 0.015, dtype=torch.float64)
    merged = {"momentum": momentum, "energy": energy}
    assert stage(solver, fields, merged, dt=0.05)
    return solver.work.scratch, energy


def test_ibm_wq_budget_is_on_the_energy_population_only() -> None:
    """
    Q2+Q3: continuum ``F`` -> ``S^f``, ``W+Q`` -> ``S^g`` only (no work on ``ft``).

    Staging-level end-to-end for the IBM contract; the full ``cylinder_finite_volume`` run
    remains a manual / campaign smoke (``case.discretization.temporal.grid=80``).
    """
    scratch, energy = _staged(stage_momentum_grid_sources)

    assert scratch.grid_sf is not None and scratch.grid_sg is not None
    assert scratch.grid_sf.abs().max() > 1e-6
    # Continuum W+Q is entirely on gt; ft carries momentum forcing only.
    torch.testing.assert_close(
        scratch.grid_sg.sum(dim=1, keepdim=True), energy, atol=1e-12, rtol=0.0
    )
    assert scratch.grid_energy_source is not None
    torch.testing.assert_close(scratch.grid_energy_source, energy, atol=1e-12, rtol=0.0)


def test_the_energy_population_source_is_zeroth_moment_only(
    uniform_cell_reference_t, d2q16_lattice
):
    """Production ``gt`` is zeroth-moment energy; force moments stay on ``ft``."""
    cell = uniform_cell_reference_t
    Q = torch.full_like(cell.rho, 0.02)
    xi = node_velocities(d2q16_lattice, cell.u, cell.temperature)
    sg = energy_population_source(
        Q, cell.static_weights, alpha=ENERGY_POPULATION_FACTOR
    )
    moments = discrete_population_moments(sg, xi)
    assert torch.allclose(moments.zeroth, Q, rtol=0, atol=1e-11)
    assert max_abs(moments.momentum) < 1e-12


def test_staging_adds_the_force_on_the_stress_of_the_populations_to_the_wu_source() -> (
    None
):
    """With ``ft`` off its equilibrium the staged ``S^f`` is the Wu source plus the
    stress source, which carries no mass, momentum or energy of its own."""
    solver = fresh_solver_for(CASE)
    solver = finite_volume_solver(solver)
    fields = uniform_fields(solver)
    generator = torch.Generator().manual_seed(5)
    ft = fields.dists["ft"]
    fields.dists["ft"] = ft + 0.02 * ft * torch.randn(
        ft.shape, dtype=ft.dtype, generator=generator
    )
    observables = fields.observables
    force = _momentum(observables["density"].shape)

    stage_momentum_grid_sources(solver, fields, {"momentum": force}, dt=DT)

    scratch = solver.work.scratch
    assert isinstance(scratch, StepScratch) and scratch.grid_sf is not None
    assert scratch.grid_acceleration is not None and solver.physics is not None
    wu = momentum_population_source(
        peculiar=solver.kinetics.relative_velocities(
            observables["velocity"], observables["temperature"]
        ),
        acceleration=scratch.grid_acceleration,
        feq=solver.kinetics.equilibrium_populations(observables)["ft"],
        temperature=observables["temperature"],
        r_specific=solver.kinetics.gas_constant,
    )
    stress = scratch.grid_sf - wu
    nodes = solver.kinetics.lattice_for(GradPopulationContract.F).peculiar_velocities(
        observables["velocity"], observables["temperature"]
    )
    assert max_abs(stress) > 1e-8
    assert max_abs(stress.sum(dim=1)) < 1e-12
    assert max_abs((stress.unsqueeze(2) * nodes).sum(dim=1)) < 1e-12
