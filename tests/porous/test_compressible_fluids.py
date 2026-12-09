# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The compressible ideal gas in a homogenized medium, on both solvers
(`neurde/porous/schemes/compressible_fluids.py`).

The matrix is rigid, at rest and thermally insulating. The gas in it is the gas in a duct of
area ``eps``: the conserved mass, momentum and energy per bulk volume are ``eps`` times
those of the gas, the fluxes are ``eps`` times its fluxes, and the walls take the force
``p grad(eps)`` and do no work. Four oracles follow.

* A gas at rest at a uniform pressure and temperature is a solution for any ``eps(x)``.
* A long sound wave that meets a step in the area is transmitted and reflected as in a duct
  whose area steps from ``eps_1`` to ``eps_2``: the pressure ratios are
  ``2 eps_1 / (eps_1 + eps_2)`` and ``(eps_1 - eps_2) / (eps_1 + eps_2)``.
* A steady flow through a contraction keeps ``eps rho w``, the stagnation enthalpy and the
  entropy where it flows: the nozzle of the quasi-one-dimensional flow.
* The drag takes its power from the flow and gives it to the gas as heat, so that the total
  energy of the gas stays and its temperature rises by the kinetic energy that the drag took
  (the finite-volume step: the lattice step has no forcing law for a gas).

The finite-volume step runs the case ``testing/finite_volume_2d_uniform`` and the lattice step the
case ``testing/minimal_compressible``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest
import torch
from neurde.forcing.laws.darcy_forchheimer import DarcyForchheimer
from neurde.initialization.context import InitializeContext
from neurde.initialization.loader import stage_boundary
from neurde.porous.schemes.compressible_fluids import PorousCompressibleFluids
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.rollout_results import forecast_on
from neurde.solver.base.kinetic_solver import KineticSolver
from tests.support.assertions import narrow
from tests.support.cases import compose_case
from tests.support.porous import porosity_file
from tests.support.solvers import build_solver, recorded, solver_default_dtype

if TYPE_CHECKING:
    from pathlib import Path

    from neurde.config.run_models import NeurdeRunConfig

type Family = Literal["finite_volume", "lbm"]

DTYPE = torch.float64
FAMILIES: tuple[Family, ...] = ("finite_volume", "lbm")
MUSCL = "++case.solver.transport.reconstruction.muscl=true"
"""The wave and the nozzle of the finite-volume step need the second-order reconstruction:
the first-order one dissipates a pulse by a third over the run."""
WAVE_STEPS: dict[Family, int] = {"finite_volume": 480, "lbm": 100}
"""The steps that a pulse takes to cross the step in the area and move on."""
WAVE_OVERRIDES: dict[Family, tuple[str, ...]] = {
    "finite_volume": (MUSCL,),
    "lbm": ("case.physics.parameters.dynamic_viscosity=0.01",),
}
"""The lattice step is stable for a pulse at a dynamic viscosity of 0.01 and above."""
TRANSMITTED: dict[Family, float] = {"finite_volume": 0.03, "lbm": 0.10}
REFLECTED: dict[Family, float] = {"finite_volume": 0.08, "lbm": 0.10}
"""
The relative tolerance of each ratio.

The lattice step leaves a few percent of a pulse going the other way and dissipates it,
and the sharp step is one cell.
"""


def gas_run(
    tmp_path: Path,
    porosity: np.ndarray,
    steps: int,
    family: Family,
    *overrides: str,
) -> tuple[KineticSolver, NeurdeRunConfig]:
    """A built gas solver of *family* and its run over the porosity *porosity* ``(nx,
    ny)``."""
    nx, ny = porosity.shape
    path = porosity_file(tmp_path / "porosity.h5", porosity)
    common = [
        f"++case.discretization.spatial.grid=[{nx},{ny}]",
        f"++case.discretization.temporal.grid={steps}",
        f"++case.porous_medium={{path: {path}}}",
        "++case.initial_conditions={}",
        *overrides,
    ]
    if family == "finite_volume":
        run_cfg = compose_case(
            "testing/finite_volume_2d_uniform",
            [*common, f"++case.discretization.spatial.length=[{nx}.0,{ny}.0]"],
        )
    else:
        run_cfg = compose_case("testing/minimal_compressible", common)
    return narrow(kinetic_solver_of(build_solver(run_cfg)[0]), KineticSolver), run_cfg


def rolled_gas(
    solver: KineticSolver,
    run_cfg: NeurdeRunConfig,
    state: dict[str, torch.Tensor],
    steps: int,
    *,
    average: int = 1,
) -> dict[str, torch.Tensor]:
    """The observables, in the variables a case states them in, that the run reaches
    from the stated *state*, averaged over its last *average* steps."""
    with torch.no_grad(), solver_default_dtype(solver):
        fields = solver.make_fields(
            observables=solver.to_solver_units(state), units="lattice"
        )
        fields = stage_boundary(
            fields, InitializeContext.from_run(run_cfg, None), solver=solver
        )
        fields = solver.seed_populations_from_observables(fields)
        if average == 1:
            forecast = solver(fields, pred_length=steps, save_results=False)
            return recorded(solver.recorded(forecast))[1]
        forecast = solver(
            fields, pred_length=steps, save_results=False, record_forecast=True
        )
        frames = forecast_on(forecast)[1]
    return {
        name: values[:, :, -average:].mean(dim=2)
        for name, values in frames.items()
        if values.ndim > 3 and values.shape[2] >= average
    }


def uniform_state(
    solver: KineticSolver, nx: int, ny: int, velocity: float = 0.0
) -> dict[str, torch.Tensor]:
    """The gas at the density one and the temperature of the medium at rest, moving at
    *velocity* along the first axis (superficially)."""
    physics = narrow(solver.physics, PorousCompressibleFluids)
    density = torch.ones(1, 1, nx, ny, dtype=DTYPE)
    moving = torch.zeros(1, 2, nx, ny, dtype=DTYPE)
    moving[:, 0] = velocity
    return {
        "density": density,
        "velocity": moving,
        "temperature": density
        * torch.as_tensor(physics.rest_temperature(), dtype=DTYPE),
    }


def test_the_pore_variables_of_a_gas_are_its_own_and_its_pressure_is_the_fluids(
    tmp_path: Path,
) -> None:
    """
    The mass per bulk volume is ``eps rho`` and the pore velocity ``u / eps``; the
    temperature is the gas's.

    The recorded pressure is ``R rho T`` of the density
    ``mass / eps`` of the gas.
    """
    porosity = np.linspace(0.4, 0.9, 16 * 16).reshape(16, 16)
    solver, _ = gas_run(tmp_path, porosity, 1, "finite_volume")
    physics = narrow(solver.physics, PorousCompressibleFluids)
    eps = torch.tensor(porosity, dtype=DTYPE)[None, None]
    density = 1.0 + 0.1 * torch.rand(1, 1, 16, 16, dtype=DTYPE)
    velocity = 0.05 * torch.rand(1, 2, 16, 16, dtype=DTYPE)
    temperature = 1.0 + 0.1 * torch.rand(1, 1, 16, 16, dtype=DTYPE)

    mass, pore = physics.pore_variables(density, velocity, eps)

    torch.testing.assert_close(mass, eps * density)
    torch.testing.assert_close(pore, velocity / eps)
    back = physics.superficial_variables(mass, pore, eps)
    torch.testing.assert_close(back[0], density)
    torch.testing.assert_close(back[1], velocity)
    r_specific = float(physics.physics_parameters.R_specific)
    torch.testing.assert_close(
        physics.get_pressure(
            {"density": mass, "temperature": temperature, "porosity": eps}
        ),
        r_specific * density * temperature,
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("profile", ["smooth", "step"])
def test_a_gas_at_rest_over_a_varying_porosity_stays_at_rest(
    tmp_path: Path, profile: str, family: Family
) -> None:
    """
    Uniform pressure and temperature, no flow. The walls take ``p grad(eps)`` and
    nothing moves to round-off.

    On the finite-volume step the face flux of the pressure leaves it in the flux of a cell at
    rest, and the population of the energy has a flux of its own at rest, which the medium
    does not weigh by the porosity of the face. On the lattice step the offset of the stream
    holds the mass ``eps rho_0`` of the gas at rest in both populations, and the divergence of
    the energy-flux defect of the energy equilibrium, which does not vanish where the mass
    varies, leaves out its value at rest.
    """
    nx, ny = 32, 8
    x = (np.arange(nx) + 0.5) / nx
    if profile == "smooth":
        porosity = 0.75 + 0.2 * np.sin(2 * np.pi * x)
    else:
        porosity = np.where(x < 0.5, 0.9, 0.5)
    solver, run_cfg = gas_run(tmp_path, np.tile(porosity[:, None], (1, ny)), 60, family)
    state = uniform_state(solver, nx, ny)

    out = rolled_gas(solver, run_cfg, state, 60)

    assert float(out["velocity"].abs().amax()) < 1e-12
    assert float((out["density"] - 1.0).abs().amax()) < 1e-12
    assert float((out["temperature"] - state["temperature"]).abs().amax()) < 1e-12


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize(("narrow_side", "wide_side"), [(0.5, 0.9), (0.9, 0.5)])
def test_a_sound_wave_across_a_step_in_the_area_is_transmitted_and_reflected_by_it(
    tmp_path: Path, narrow_side: float, wide_side: float, family: Family
) -> None:
    """
    A right-going pulse of 1e-3 of the density in a medium of porosity ``eps_1`` meets
    a.

    step to ``eps_2``. The pressure that goes on is ``2 eps_1 / (eps_1 + eps_2)`` of the
    pulse, and the pressure that comes back is ``(eps_1 - eps_2) / (eps_1 + eps_2)`` of it.

    On the finite-volume step the energy flux of the wave crosses the step in the area of the
    pores, and the walls do no work on it: with the work of the walls left in the energy flux,
    the reflection is a quarter short.
    """
    nx, ny, step_at = 96, 4, 48
    eps_1, eps_2 = narrow_side, wide_side
    porosity = np.where(np.arange(nx) < step_at, eps_1, eps_2)
    steps = WAVE_STEPS[family]
    solver, run_cfg = gas_run(
        tmp_path,
        np.tile(porosity[:, None], (1, ny)),
        steps,
        family,
        *WAVE_OVERRIDES[family],
    )
    physics = narrow(solver.physics, PorousCompressibleFluids)
    gamma = float(physics.physics_parameters.specific_heat_ratio)
    r_specific = float(physics.physics_parameters.R_specific)
    base = float(torch.as_tensor(physics.rest_temperature()))
    celerity = (gamma * r_specific * base) ** 0.5
    amplitude, width, centre = 1e-3, 5.0, 24.0
    x = torch.arange(nx, dtype=DTYPE) + 0.5
    pulse = amplitude * torch.exp(-0.5 * ((x - centre) / width) ** 2)

    def column(values: torch.Tensor) -> torch.Tensor:
        return values[None, None, :, None].expand(1, 1, nx, ny).contiguous()

    velocity = torch.zeros(1, 2, nx, ny, dtype=DTYPE)
    velocity[:, 0] = (eps_1 * celerity * pulse)[None, :, None]
    # an isentropic wave: the density, the temperature and the pore velocity move together
    out = rolled_gas(
        solver,
        run_cfg,
        {
            "density": column(1.0 + pulse),
            "velocity": velocity,
            "temperature": column(base * (1.0 + (gamma - 1.0) * pulse)),
        },
        steps,
    )

    pressure = out["pressure"][0, 0, :, 0] / (r_specific * base) - 1.0
    transmitted = float(pressure[step_at:].max()) / (gamma * amplitude)
    wave = pressure[:step_at]
    reflected = (float(wave.max()) if eps_1 > eps_2 else float(wave.min())) / (
        gamma * amplitude
    )
    mass = float(
        (torch.tensor(porosity, dtype=DTYPE) * out["density"][0, 0, :, 0]).sum()
    )
    start = float((torch.tensor(porosity, dtype=DTYPE) * (1.0 + pulse)).sum())
    assert transmitted == pytest.approx(
        2 * eps_1 / (eps_1 + eps_2), rel=TRANSMITTED[family]
    )
    assert reflected == pytest.approx(
        (eps_1 - eps_2) / (eps_1 + eps_2), rel=REFLECTED[family]
    )
    assert mass == pytest.approx(start, rel=1e-8)


@pytest.mark.parametrize("family", FAMILIES)
def test_a_steady_flow_through_a_contraction_is_the_nozzle_of_the_quasi_one_dimensional_flow(
    tmp_path: Path, family: Family
) -> None:
    """
    A subsonic flow in at the left through a porosity that falls from 0.9 to 0.45 over a
    Gaussian, out at the right. Once the sound has left, the mass flux ``eps rho w`` is
    the same at every cell, the stagnation enthalpy ``cp T + w^2 / 2`` and the entropy
    ``p / rho^gamma`` do not change along the flow, and the pore velocity grows with the
    area.

    The finite-volume step holds a stated state in and a zero-gradient face out. The
    lattice step has an inlet and a pressure outlet at the reference pressure, and its
    flow rings, so that the test averages the last 400 steps. Without the energy of the
    walls taken out of the energy flux the finite-volume step drifts by a fifth of the
    three or more.
    """
    nx, ny, inflow = 48, 4, 0.09
    x = np.arange(nx) + 0.5
    profile = 0.9 - 0.45 * np.exp(-(((x - nx / 2) / (nx / 8)) ** 2))
    if family == "finite_volume":
        steps, average = 700, 1
        faces = (
            "++case.boundary_conditions={x: {low: {type: fixed_state, "
            f"state: [1.0, {inflow}, 0.0, 1.0]}}, high: {{type: neuman}}}}, "
            "Periodic: {axes: [y]}}",
            MUSCL,
        )
        tolerance = {"mass": 0.02, "enthalpy": 2e-3, "entropy": 1e-3, "ratio": 0.04}
    else:
        steps, average = 1500, 400
        faces = (
            "++case.boundary_conditions={x: {low: {type: inlet}, "
            "high: {type: pressure_outlet, pressure: 0.2}}, Periodic: {axes: [y]}}",
            "case.physics.parameters.dynamic_viscosity=0.02",
            "++case.physics.parameters.mach=0.15",
        )
        tolerance = {"mass": 1e-3, "enthalpy": 1e-2, "entropy": 1e-2, "ratio": 0.08}
    solver, run_cfg = gas_run(
        tmp_path,
        np.tile(profile[:, None], (1, ny)),
        steps,
        family,
        "~case.boundary_conditions",
        *faces,
    )
    parameters = narrow(solver.physics, PorousCompressibleFluids).physics_parameters
    gamma, cv = float(parameters.specific_heat_ratio), float(parameters.Cv)
    start = uniform_state(solver, nx, ny, inflow if family == "finite_volume" else 0.0)

    out = rolled_gas(solver, run_cfg, start, steps, average=average)

    interior = slice(4, nx - 4)
    density = out["density"][0, 0, :, 0].numpy()
    pore = out["velocity"][0, 0, :, 0].numpy() / profile
    temperature = out["temperature"][0, 0, :, 0].numpy()
    pressure = out["pressure"][0, 0, :, 0].numpy()

    def spread(values: np.ndarray) -> float:
        return float(
            (values[interior].max() - values[interior].min()) / values[interior].mean()
        )

    assert spread(profile * density * pore) < tolerance["mass"]
    assert spread(gamma * cv * temperature + 0.5 * pore**2) < tolerance["enthalpy"]
    assert spread(pressure / density**gamma) < tolerance["entropy"]
    assert pore[interior].max() / pore[interior].min() == pytest.approx(
        2.0, rel=tolerance["ratio"]
    )


def test_the_drag_gives_its_power_to_the_gas_as_heat(tmp_path: Path) -> None:
    """
    A gas of porosity 0.6 that moves is slowed by Darcy's drag at the rate ``eps mu /
    (rho K)``.

    The total energy of the gas stays, and its temperature rises by the kinetic energy
    that the drag took over the heat capacity. Without the energy source of the law the
    energy of the gas falls by that kinetic energy and the temperature stays.
    """
    nx = ny = 16
    eps, steps, start = 0.6, 300, 0.1
    solver, run_cfg = gas_run(
        tmp_path,
        np.full((nx, ny), eps),
        steps,
        "finite_volume",
        "++case.physics.parameters.dynamic_viscosity=1e-3",
        "++case.physics.forcing_term={type: darcy_forchheimer, grain_diameter: 1.0, "
        "forchheimer: false}",
    )
    law = narrow(solver.forcing_term, DarcyForchheimer)
    cv = float(solver.physics.physics_parameters.Cv)
    state = uniform_state(solver, nx, ny, start)

    def energy(observables: dict[str, torch.Tensor]) -> float:
        pore = observables["velocity"] / eps
        return float(
            (
                eps
                * observables["density"]
                * (
                    cv * observables["temperature"]
                    + 0.5 * pore.square().sum(1, keepdim=True)
                )
            ).sum()
        )

    out = rolled_gas(solver, run_cfg, state, steps)

    time = float(out["time"].flatten()[-1])
    permeability = eps**3 / (law.kozeny_constant * (1.0 - eps) ** 2)
    rate = eps * 1e-3 / permeability
    speed = float(out["velocity"][0, 0].mean())
    assert speed == pytest.approx(start * np.exp(-rate * time), rel=0.02)
    assert energy(out) == pytest.approx(energy(state), rel=1e-3)
    kinetic = 0.5 * (start**2 - speed**2) / eps**2
    rise = float(out["temperature"].mean()) - float(state["temperature"].mean())
    assert rise == pytest.approx(kinetic / cv, rel=0.02)
