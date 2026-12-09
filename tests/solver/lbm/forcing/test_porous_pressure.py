# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The pressure of a porous medium in the LBM
(``PorousWeaklyCompressibleIsothermalFluids.wall_force``).

The populations carry the mass per bulk volume ``M = eps rho``, so their equilibrium has the
pressure ``c_s^2 M``. The volume-averaged momentum equation has the momentum flux ``eps p``
of the fluid's own pressure ``p = c_s^2 (rho - rho_0)`` [@Whitaker1969; @Gusev2026, Eq. 3],
and the walls of the pores take ``p grad(eps)``. The physics adds that force, and the stream
holds the medium at rest by the offset of its populations
(:meth:`~neurde.solver.lbm.solver.LBMSolver.build_rest_offset`). These tests pin the force and
the offset where they act and in the flows whose answer does not depend on the LBM:

* a fluid at a uniform pressure stays at rest (``eps grad(p) = 0``), and a medium at rest holds
  with the offset and drifts without it,
* Darcy's law through layers in series, ``v = G / (nu <1 / K>)``, which the
  ``-grad(eps p)`` of [@Guo2002b] gives as ``G <eps> / (nu <eps / K>)`` instead,
* the Brinkman equation through layers in parallel, whose viscous stress is in the gradient
  of the volume-averaged velocity: ``d_y(nu_e d_y v) - (eps nu / K) v + eps G = 0``,
* a plane pulse through a step in porosity, whose reflection and transmission of the fluid's
  pressure ``p`` are those of the impedance ``rho_0 c / eps`` (the linear acoustics of the
  volume-averaged model).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from neurde.initialization.loader import run_initialize
from neurde.physics_schemes.base.moment_source import MomentSource
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.physics import (
    WeaklyCompressibleIsothermalFluids,
)
from neurde.porous.physics import LBMPorousPhysics
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.rollout_results import forecast_on
from tests.support.cases import compose_case
from tests.support.forcing import COLLISIONS
from tests.support.lbm import lbm_solver
from tests.support.porous import (
    brinkman_profile,
    edge_porosity,
    permeability,
    porosity_file,
)
from tests.support.solvers import (
    build_solver,
    rollout_from_case_initialize,
    solver_default_dtype,
)

SHEAR = "doubly_periodic/shear_layer"
SLAB = "poiseuille/channel"
PERIODIC = (
    "~case.boundary_conditions",
    "++case.boundary_conditions={Periodic: {axes: [x, y]}}",
)


def drag(grain: float, force: float, *, forchheimer: bool = False) -> str:
    return (
        f"++case.physics.forcing_term={{type: darcy_forchheimer, grain_diameter: {grain}, "
        f"forchheimer: {str(forchheimer).lower()}, force: [{force}, 0.0]}}"
    )


def slab(
    porosity: np.ndarray,
    tmp_path: Path,
    *,
    grain: float,
    force: float,
    steps: int,
    extra: Sequence[str] = (),
) -> tuple[np.ndarray, float]:
    """The streamwise velocity ``(T, nx, ny)`` of the periodic channel over the porosity
    ``(nx, ny)`` driven by *force* through Darcy's drag, and the physics' viscosity."""
    run_cfg = compose_case(
        SLAB,
        [
            f"case.discretization.temporal.grid={steps}",
            f"case.discretization.spatial.grid={list(porosity.shape)}".replace(" ", ""),
            *PERIODIC,
            drag(grain, force),
            f"++case.porous_medium={{path: {porosity_file(tmp_path / 'porosity.h5', porosity)}}}",
            "case.physics.parameters.mach=0.02",
            *extra,
        ],
    )
    solver, discretization = build_solver(run_cfg)
    viscosity = float(lbm_solver(solver).physics.require_kinematic_viscosity_lattice())
    _, recorded = rollout_from_case_initialize(
        solver, run_cfg, discretization, steps=steps
    )
    return recorded["velocity"][0, 0].numpy(), viscosity


def test_the_wall_force_is_the_pressure_times_the_gradient_of_the_porosity(
    tmp_path: Path,
) -> None:
    """``p' grad(eps)`` for the fluctuation pressure ``p' = c_s^2 (rho - rho_0)`` of the
    density ``rho = M / eps`` of the fluid, a porosity that varies along both axes at
    different rates; a clear fluid has none."""
    n = 64
    x = np.arange(n)
    along_x = 0.15 * np.sin(2 * np.pi * x / n)[:, None]
    along_y = 0.1 * np.sin(4 * np.pi * x / n)[None, :]
    porosity = 0.6 + along_x + along_y
    overrides = [f"case.discretization.spatial.grid=[{n},{n}]"]
    medium = f"++case.porous_medium={{path: {porosity_file(tmp_path / 'porosity.h5', porosity)}}}"
    generator = torch.Generator().manual_seed(3)
    shape = (1, 1, n, n)
    fluid = 1 + 0.01 * torch.randn(shape, generator=generator, dtype=torch.float64)

    def force_in(*extra: str) -> tuple[torch.Tensor | None, float]:
        solver, _ = build_solver(compose_case(SHEAR, [*overrides, *extra]))
        solver = lbm_solver(solver)
        physics = solver.physics
        assert isinstance(physics, WeaklyCompressibleIsothermalFluids)
        mass = fluid.to(solver.numeric.dtype) * torch.as_tensor(
            porosity, dtype=solver.numeric.dtype
        )
        with torch.no_grad(), solver_default_dtype(solver):
            fields = solver.make_fields(
                observables={
                    "density": mass,
                    "velocity": torch.zeros((1, 2, n, n), dtype=solver.numeric.dtype),
                    "temperature": torch.full(shape, 1 / 3, dtype=solver.numeric.dtype),
                },
                units="lattice",
            )
            source = (
                physics.wall_force(fields, mass)
                if isinstance(physics, LBMPorousPhysics)
                else None
            )
        sound = float(physics.physics_parameters.fluid_sound_speed) ** 2
        return None if source is None else source.force, sound

    force, sound = force_in(medium)
    clear, _ = force_in()

    assert clear is None
    assert force is not None
    gradient = np.stack(
        [
            np.broadcast_to(
                0.15 * 2 * np.pi / n * np.cos(2 * np.pi * x / n)[:, None],
                porosity.shape,
            ),
            np.broadcast_to(
                0.1 * 4 * np.pi / n * np.cos(4 * np.pi * x / n)[None, :],
                porosity.shape,
            ),
        ]
    )
    expected = sound * (fluid[0, 0].numpy() - 1) * gradient
    np.testing.assert_allclose(
        force[0].numpy(), expected, atol=2e-2 * np.abs(expected).max()
    )


@pytest.mark.parametrize("collision", ["bgk", "entropic_bgk", "kbc"])
def test_a_fluid_at_a_uniform_pressure_in_a_heterogeneous_medium_stays_at_rest(
    collision: str, tmp_path: Path
) -> None:
    """
    A case that states the density ``rho_0 + eps p / c_s^2`` at rest states the fluid at
    the uniform pressure ``p``.

    The populations carry ``eps (rho_0 + p / c_s^2)``, and the force
    of the walls of the pores, ``p grad(eps)``, balances the ``-c_s^2 grad(M)`` of their
    pressure: ``-eps grad(p) = 0``. The pressure the run records is that uniform ``p``.
    Without the force it accelerates (``p grad(eps)`` a step), to a speed more than ten
    times the one it keeps.
    """
    n, steps, pressure = 32, 200, 3e-4
    porosity = np.ones((n, n)) * edge_porosity(n, 4.0)[:, None]
    run_cfg = compose_case(
        SHEAR,
        [
            *COLLISIONS[collision],
            f"case.discretization.spatial.grid=[{n},{n}]",
            f"case.discretization.temporal.grid={steps}",
            f"++case.porous_medium={{path: {porosity_file(tmp_path / 'porosity.h5', porosity)}}}",
        ],
    )

    def rest(*, with_force: bool) -> tuple[float, np.ndarray]:
        """The largest speed of the run and the recorded pressure at its end."""
        solver, discretization = build_solver(run_cfg)
        physics = lbm_solver(solver).physics
        solver = kinetic_solver_of(solver)
        with torch.no_grad(), solver_default_dtype(solver):
            observables = dict(
                run_initialize(solver, run_cfg, discretization).fields.observables
            )
            reference = float(physics.physics_parameters.reference.density)
            sound_squared = float(physics.physics_parameters.fluid_sound_speed) ** 2
            dtype = observables["velocity"].dtype
            observables["density"] = (
                reference
                + pressure
                / sound_squared
                * torch.as_tensor(porosity, dtype=dtype)[None, None]
            )
            observables["velocity"] = torch.zeros_like(observables["velocity"])
            fields = solver.seed_populations_from_observables(
                solver.make_fields(observables=observables, units="lattice")
            )
            if with_force:
                forecast = solver(
                    fields, pred_length=steps, save_results=False, record_forecast=True
                )
            else:
                with patch.object(physics, "wall_force", return_value=MomentSource()):
                    forecast = solver(
                        fields,
                        pred_length=steps,
                        save_results=False,
                        record_forecast=True,
                    )
        _, recorded = forecast_on(forecast)
        return (
            float(recorded["velocity"].abs().amax()),
            recorded["pressure"][0, 0, -1].numpy(),
        )

    speed, recorded_pressure = rest(with_force=True)

    assert speed < rest(with_force=False)[0] / 10
    np.testing.assert_allclose(recorded_pressure, pressure, rtol=0.05)


@pytest.mark.parametrize("collision", ["bgk", "entropic_bgk", "kbc"])
def test_a_medium_at_rest_holds_by_the_offset_of_the_stream(
    collision: str, tmp_path: Path
) -> None:
    """
    A fluid of density ``rho_0`` at rest over a porosity that steps is at the pressure
    zero, and no force acts. The populations still carry the mass ``eps rho_0``, and
    the.

    stream moves it: the momentum that it gives is ``-c_s^2 grad(M)``. The offset of the
    stream, ``f_rest - stream(f_rest)``, takes that out, and the medium stays at rest to
    round-off. Without the offset the same medium sends out a flow of the order of the
    Mach number.
    """
    n, steps = 32, 40
    porosity = np.ones((n, n)) * edge_porosity(n, 0.3)[:, None]
    run_cfg = compose_case(
        SHEAR,
        [
            *COLLISIONS[collision],
            f"case.discretization.spatial.grid=[{n},{n}]",
            f"case.discretization.temporal.grid={steps}",
            f"++case.porous_medium={{path: {porosity_file(tmp_path / 'porosity.h5', porosity)}}}",
        ],
    )

    def speed(*, offset: bool) -> float:
        """The largest speed that the medium at rest reaches."""
        solver, discretization = build_solver(run_cfg)
        solver = lbm_solver(solver)
        with torch.no_grad(), solver_default_dtype(solver):
            observables = dict(
                run_initialize(solver, run_cfg, discretization).fields.observables
            )
            observables["density"] = torch.ones_like(observables["density"])
            observables["velocity"] = torch.zeros_like(observables["velocity"])
            fields = solver.make_fields(observables=observables, units="lattice")
            if offset:
                fields = solver.seed_populations_from_observables(fields)
                forecast = solver(
                    fields, pred_length=steps, save_results=False, record_forecast=True
                )
            else:
                with patch.object(
                    solver,
                    "build_rest_offset",
                    return_value={"F": torch.zeros(1, solver.lattice.Q, n, n)},
                ):
                    fields = solver.seed_populations_from_observables(fields)
                    forecast = solver(
                        fields,
                        pred_length=steps,
                        save_results=False,
                        record_forecast=True,
                    )
        _, recorded = forecast_on(forecast)
        return float(recorded["velocity"].abs().amax())

    assert speed(offset=True) < 1e-12
    assert speed(offset=False) > 1e-4


def test_darcys_law_holds_through_layers_in_series(tmp_path: Path) -> None:
    """
    Driven by a body force ``G`` through Darcy's drag, with a period of two layers of
    porosity 0.4 and 0.8 (and so of permeability ``K``), the flux through the series is
    ``v = G / (nu <1 / K>)``, harmonic in ``K``.

    The pressure of the equation of [@Guo2002b]
    weighs the layers by ``eps``, ``G <eps> / (nu <eps / K>)``, 43 % more here.
    """
    nx, ny, grain, force = 64, 8, 10.0, 1e-6
    column = edge_porosity(nx, 3.0)
    velocity, viscosity = slab(
        np.ones((nx, ny)) * column[:, None],
        tmp_path,
        grain=grain,
        force=force,
        steps=3000,
    )
    conductivity = permeability(column, grain)
    darcy = force / (viscosity * np.mean(1 / conductivity))
    weighted = force * column.mean() / (viscosity * np.mean(column / conductivity))

    assert velocity[-1].mean() == pytest.approx(darcy, rel=5e-3)
    assert weighted / darcy > 1.4
    assert abs(velocity[-1].mean() - velocity[-100].mean()) < 1e-4 * darcy


@pytest.mark.parametrize("exponent", [1.0, 0.5])
def test_the_brinkman_stress_of_layers_in_parallel_is_in_the_gradient_of_the_velocity(
    exponent: float, tmp_path: Path
) -> None:
    """
    Flow along layers of porosity ``0.7 + 0.2 sin`` with a viscosity ``nu
    eps^-exponent``

    (``subgrid.effective: bruggeman``): the profile is the solution of
    ``d_y(nu_e d_y v) - ...``, not of ``nu_e d_yy v - ...`` (which it is 2 to 5 % from).
    """
    nx, ny, grain, force = 4, 64, 18.0, 1e-6
    porosity = 0.7 + 0.2 * np.sin(2 * np.pi * (np.arange(ny) + 0.5) / ny)
    velocity, viscosity = slab(
        np.ones((nx, 1)) * porosity[None, :],
        tmp_path,
        grain=grain,
        force=force,
        steps=4000,
        extra=[
            "case.physics.parameters.reynolds=0.5",
            f"++case.subgrid.effective={{type: bruggeman, exponent: {exponent}}}",
        ],
    )
    profile = velocity[-1].mean(axis=0)
    divergence, constant = (
        brinkman_profile(
            porosity,
            viscosity=viscosity,
            exponent=exponent,
            grain=grain,
            force=force,
            divergence_form=form,
        )
        for form in (True, False)
    )

    def distance(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    assert distance(profile, divergence) < 3e-3
    assert distance(profile, constant) > 0.02


@pytest.mark.parametrize(
    ("ramp", "width"), [(0.5, 10.0), (3.0, 20.0)], ids=("sharp", "smooth")
)
def test_a_pulse_through_a_step_in_porosity_reflects_the_fluids_pressure_at_the_impedance_ratio(
    ramp: float, width: float, tmp_path: Path
) -> None:
    """
    A right-going Gaussian pulse of ``width`` cells passes from porosity 0.9 to 0.4 over
    a ``tanh`` ramp of *ramp* cells. The fluid's pressure ``p' / eps`` and the velocity
    are.

    continuous across the step, the impedance is ``rho_0 c / eps``, and the pressure reflects
    ``(eps_1 - eps_2) / (eps_1 + eps_2)`` and transmits one more than that. The pressure the run
    records is the fluid's; the populations' own, ``p'``, transmits ``eps_2 / eps_1`` times as
    much, and without the force of the medium a pulse reflects none of it. A ramp wider than
    the pulse reflects less and a sharp one disperses the transmitted peak, hence the two
    cases.
    """
    nx, ny, steps = 512, 4, 400
    first, second = 0.9, 0.4
    x = np.arange(nx)
    porosity = first + (second - first) * 0.5 * (1 + np.tanh((x - nx / 2) / ramp))
    run_cfg = compose_case(
        SHEAR,
        [
            f"case.discretization.spatial.grid=[{nx},{ny}]",
            f"case.discretization.temporal.grid={steps}",
            "case.physics.parameters.mach=0.05",
            "case.physics.parameters.reynolds=2000.0",
            "++case.initial_conditions.lambda=30",
            f"++case.porous_medium={{path: {porosity_file(tmp_path / 'porosity.h5', porosity[:, None] * np.ones((1, ny)))}}}",
        ],
    )
    solver, discretization = build_solver(run_cfg)
    solver = kinetic_solver_of(solver)
    physics = solver.physics
    assert isinstance(physics, WeaklyCompressibleIsothermalFluids)
    sound = float(physics.physics_parameters.fluid_sound_speed)
    reference = float(physics.physics_parameters.reference.density)
    amplitude = 1e-4
    with torch.no_grad(), solver_default_dtype(solver):
        observables = dict(
            run_initialize(solver, run_cfg, discretization).fields.observables
        )
        dtype = observables["velocity"].dtype
        pulse = torch.as_tensor(
            amplitude * np.exp(-0.5 * ((x - nx / 4) / width) ** 2), dtype=dtype
        )
        density = reference + pulse[:, None].expand(nx, ny)[None, None]
        velocity = torch.zeros_like(observables["velocity"])
        velocity[:, 0] = sound * (density[:, 0] - reference) / reference
        observables["density"], observables["velocity"] = density, velocity
        fields = solver.seed_populations_from_observables(
            solver.make_fields(observables=observables, units="lattice")
        )
        recorded = solver(
            fields, pred_length=steps, save_results=False, record_forecast=True
        )
    fluid = recorded.observables["pressure"][0, 0].numpy().mean(axis=2)
    fluctuation = fluid * porosity[None, :]
    incident = np.abs(fluid[100]).max()
    near = 10
    left, right = fluid[-1, : nx // 2 - near], fluid[-1, nx // 2 + near :]
    reflected = left[np.abs(left).argmax()] / incident
    transmitted = right[np.abs(right).argmax()] / incident
    reflection = (first - second) / (first + second)

    assert reflected == pytest.approx(reflection, abs=0.02)
    assert transmitted == pytest.approx(1 + reflection, abs=0.06)
    own = fluctuation[-1, nx // 2 + near :]
    assert own[np.abs(own).argmax()] / (first * incident) == pytest.approx(
        (1 + reflection) * second / first, abs=0.06
    )
