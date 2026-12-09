# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Population forcing on the finite-volume solver (`neurde/solver/finite_volume/forcing/policy.py`): a
case's ``forcing_term`` is attached when the solver is built, and its energy source
moves a quiet 2D box without refusing steps."""

from __future__ import annotations

import pytest
import torch
from neurde.forcing.laws.linear import LinearForcingTerm
from neurde.forcing.laws.uniform_energy import UniformEnergyForcing
from neurde.solver.finite_volume.forcing.policy import (
    build_forcing_law,
    resolve_force_centering,
)
from tests.support.assertions import present
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import (
    finite_volume_solver,
    uniform_energy_forcing_overrides,
)
from tests.support.solvers import (
    build_finite_volume,
    fresh_solver_for,
)

BOX = "testing/finite_volume_2d_uniform"


@pytest.mark.parametrize(
    "transport",
    [(), ("~case.solver.transport", "++case.solver.transport={type: semi_lagrangian}")],
    ids=["face_flux", "semi_lagrangian"],
)
def test_a_uniform_energy_source_heats_the_box_and_every_step_is_accepted(
    transport: tuple[str, ...],
) -> None:
    run_cfg = compose_case(
        BOX,
        [
            "case.discretization.spatial.grid=[12,12]",
            *transport,
            *uniform_energy_forcing_overrides(),
        ],
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    fields = initial_fields(run_cfg, solver)
    T0 = fields.observables["temperature"].clone()

    with torch.no_grad():
        out = solver(fields, pred_length=8, save_results=False)

    assert solver.rollout_stats.stop_reason == "completed"
    assert solver.rollout_stats.accepted_steps == 8
    assert torch.isfinite(out.observables["velocity"]).all()
    assert torch.isfinite(out.observables["temperature"]).all()
    assert out.observables["temperature"].gt(T0).any()


def test_resolve_force_centering_from_forcing_term() -> None:
    """The centering a case's ``forcing_term`` states is the one the solver resolves."""
    forcing = (
        "+case.physics.forcing_term={type: linear, rate: 0.01, "
        "force_centering: trapezoid}"
    )
    solver = finite_volume_solver(
        fresh_solver_for("testing/finite_volume_raw_sod", forcing)
    )
    physics_config = compose_case(
        "testing/finite_volume_raw_sod", [forcing]
    ).case.physics

    assert resolve_force_centering(solver, physics_config) == "trapezoid"
    assert solver.force_centering == "trapezoid"


def test_force_centering_defaults_to_explicit() -> None:
    solver = finite_volume_solver(
        fresh_solver_for(CASE, GRID_6X6, *uniform_energy_forcing_overrides())
    )

    assert solver.force_centering == "explicit"


CASE = "testing/finite_volume_2d_uniform"


GRID_6X6 = "case.discretization.spatial.grid=[6,6]"


RAW_SOD = "testing/finite_volume_raw_sod"


def test_build_forcing_law_none_without_config() -> None:
    solver = finite_volume_solver(fresh_solver_for(RAW_SOD))

    physics_config = compose_case(RAW_SOD).case.physics

    assert build_forcing_law(solver, physics_config) is None


def test_build_forcing_law_linear() -> None:
    forcing = "+case.physics.forcing_term={type: linear, rate: 0.05}"
    solver = finite_volume_solver(fresh_solver_for(RAW_SOD, forcing))
    physics_config = compose_case(RAW_SOD, [forcing]).case.physics

    law = build_forcing_law(solver, physics_config)

    assert isinstance(law, LinearForcingTerm)
    assert float(law.rate) == pytest.approx(0.05)


def test_finite_volume_refuses_forcing_for_a_physics_with_no_gas_constant() -> None:
    """The force on the populations is written with the gas constant of the physics, and
    the policy says so before a law is built: compressible MHD has none (the isothermal
    fluid has, and takes the force)."""
    run_cfg = compose_case(
        "testing/minimal_compressible_mhd_finite_volume",
        ["+case.physics.forcing_term={type: linear, rate: 0.01}"],
    )

    with pytest.raises(NotImplementedError, match="needs the gas constant"):
        build_finite_volume(run_cfg)


def test_finite_volume_refuses_a_mass_source_and_a_quadrupole_stress_at_build() -> None:
    """The step turns a momentum and an energy source into population sources and has no
    channel for a monopole or a stress, which the law declares."""
    run_cfg = compose_case(
        "testing/finite_volume_weakly_compressible_2d",
        [
            "+case.physics.forcing_term={type: multipole_sources, sources: "
            "[{type: monopole, position: [16, 16], amplitude: 0.0005, width: 3.0}]}"
        ],
    )

    with pytest.raises(
        NotImplementedError,
        match=r"does not step a mass source or a quadrupole stress yet "
        r"\(multipole_sources on \w+\)",
    ):
        build_finite_volume(run_cfg)


FORCED_SOD = "sod/default"


def _uniform_energy(**law: float | str) -> str:
    """The Hydra override that adds a ``uniform_energy`` forcing term with *law*'s
    settings."""
    settings = ", ".join(f"{key}: {value}" for key, value in law.items())
    return f"+case.physics.forcing_term={{type: uniform_energy, {settings}}}"


def test_build_finite_volume_forcing_uniform_energy():
    solver = fresh_solver_for(FORCED_SOD, _uniform_energy(rate=0.02))
    law = finite_volume_solver(solver).forcing_term
    assert isinstance(law, UniformEnergyForcing)
    rho = torch.ones(1, 1, 4, 4, dtype=torch.float64)
    sources, _ = law.calculate_sources(
        {"density": rho, "velocity": torch.zeros(1, 2, 4, 4)},
        dt=0.1,
        step=1,
        state=None,
    )
    assert "energy" in sources
    assert sources["energy"].shape == rho.shape
    assert float(sources["energy"].mean()) == pytest.approx(0.02)


def test_a_law_without_a_momentum_source_has_no_half_step():
    """No momentum source means no half-step shift to read."""
    solver = fresh_solver_for(FORCED_SOD, _uniform_energy(rate=0.02))
    law = finite_volume_solver(solver).forcing_term
    velocity = torch.full((1, 2, 4, 4), 0.3, dtype=torch.float64)

    assert present(law).half_step_source({"velocity": velocity}, step=1).empty
