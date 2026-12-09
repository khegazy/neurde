# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The density / pressure outlet (`...boundaries.domain.pressure_outlet`): the
equilibrium of the prescribed mass and the interior's velocity plus the interior's non-
equilibrium part, applied on a real solver's own east face."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from neurde.constants import PRESSURE_OUTLET_TAU_FLOOR
from neurde.fields import Fields
from neurde.physics_schemes.common.capabilities import StatedByPressure
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.physics import (
    WeaklyCompressibleIsothermalFluids,
)
from neurde.solver.base import BaseSolver
from neurde.solver.lbm.boundaries.domain.pressure_outlet import PressureOutlet
from neurde.solver.lbm.solver import LBMSolver
from tests.support.contexts import CPU64
from tests.support.ibm import lattice_fields, varied_lattice_fields, with_energy
from tests.support.lbm import (
    domain_boundary,
    face_boundary_solver,
    lbm_solver,
    with_rest_state,
)
from tests.support.porous import porosity_file
from tests.support.solvers import solver_units


def _stated(solver: LBMSolver) -> StatedByPressure:
    physics = solver.physics
    assert isinstance(physics, StatedByPressure)
    return physics


def test_pressure_outlet_rejects_both_mass_and_pressure() -> None:
    with pytest.raises(ValueError, match="a mass or a pressure"):
        PressureOutlet(
            N_spatial_dims=2,
            dimensions=[0],
            boundaries=[1],
            numeric=CPU64,
            mass=1.0,
            pressure=1.0,
        )


def test_pressure_outlet_rejects_a_face_relaxation_floor_below_one_half() -> None:
    with pytest.raises(ValueError, match="tau_floor"):
        PressureOutlet(
            N_spatial_dims=2,
            dimensions=[0],
            boundaries=[1],
            numeric=CPU64,
            tau_floor=0.4,
        )


def _near_equilibrium_fields(solver: BaseSolver, grid: tuple[int, int]) -> Fields:
    """Fields whose ``F`` is the lattice weights perturbed by a few percent."""
    lattice = lbm_solver(solver).lattice
    assert lattice is not None and lattice.static_weights is not None
    generator = torch.Generator().manual_seed(7)
    noise = 1.0 + 0.05 * torch.rand(
        1, lattice.Q, *grid, generator=generator, dtype=torch.float64
    )
    populations = lattice.static_weights.reshape(1, -1, 1, 1) * noise
    return lattice_fields(
        grid,
        velocity=[0.0, 0.0],
        dists=with_energy(populations),
        temperature=0.2,
    )


def _varied_fields(solver: BaseSolver, grid: tuple[int, int]) -> Fields:
    """Populations near the weights under observables that differ from cell to cell: a state in
    which the interior's velocity and the face's own are told apart."""
    fields = varied_lattice_fields(grid, seed=3)
    fields.dists.update(_near_equilibrium_fields(solver, grid).dists)
    return fields


def _east_face_channels(solver: BaseSolver) -> tuple[torch.Tensor, torch.Tensor]:
    """Known (``c_x >= 0``) and unknown (``c_x < 0``) channels on the east face."""
    c_x = lbm_solver(solver).lattice.integer_links[:, 0]
    return torch.nonzero(c_x >= 0).flatten(), torch.nonzero(c_x < 0).flatten()


def test_the_unknowns_are_the_face_equilibrium_plus_the_interior_departure_from_its_own() -> (
    None
):
    """
    The face holds the prescribed mass and the interior's velocity, its known populations
    are untouched and each unknown is ``Feq_a(rho_b, u_E) + [f_a(E) - Feq_a(E)]``.

    The face's own velocity before the call differs from the interior's, so a closure
    that kept it, or took the normal one from the known populations, would show.
    """
    grid = (6, 4)
    solver = face_boundary_solver(
        "pressure_outlet",
        grid=grid,
        mass=1.25,
        temperature=0.2,
        corner_mode="face",
    )
    solver = lbm_solver(solver)
    fields = _varied_fields(solver, grid)
    before = fields.dists["F"].clone()
    interior_velocity = fields.observables["velocity"][:, :, -2, :].clone()
    assert not torch.allclose(
        fields.observables["velocity"][:, :, -1, :], interior_velocity
    )

    out = domain_boundary(solver)(solver, fields)

    known, unknown = _east_face_channels(solver)
    torch.testing.assert_close(
        out.observables["density"][:, :, -1, :],
        torch.full((1, 1, 4), 1.25, dtype=torch.float64),
    )
    torch.testing.assert_close(
        out.observables["velocity"][:, :, -1, :], interior_velocity
    )
    torch.testing.assert_close(out.dists["F"][:, known, -1, :], before[:, known, -1, :])
    feq = solver.equilibrium_at_observables(
        "F", out.observables, fields=out, context="test"
    )
    for a in unknown.tolist():
        torch.testing.assert_close(
            out.dists["F"][:, a, -1, :],
            feq[:, a, -1, :] + before[:, a, -2, :] - feq[:, a, -2, :],
        )


def test_a_state_at_the_prescribed_mass_and_the_interior_velocity_is_left_alone() -> (
    None
):
    """A uniform flow at the outlet's mass is a fixed point of the condition: the
    interior has no non-equilibrium part and the face's equilibrium is the
    interior's."""
    grid = (6, 4)
    solver = face_boundary_solver(
        "pressure_outlet",
        grid=grid,
        mass=1.25,
        temperature=0.2,
        corner_mode="face",
    )
    solver = lbm_solver(solver)
    fields = lattice_fields(grid, velocity=[0.03, -0.02], density=1.25, temperature=0.2)
    equilibrium = solver.equilibrium_at_observables(
        "F", fields.observables, fields=fields, context="test"
    )
    fields.dists.update(with_energy(equilibrium))

    out = domain_boundary(solver)(solver, fields)

    torch.testing.assert_close(out.dists["F"], equilibrium, rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    "keep_periodic",
    [
        pytest.param(False, id="open-transverse-axis-resets-corners"),
        pytest.param(True, id="periodic-transverse-axis-has-no-corners"),
    ],
)
def test_pressure_outlet_corners_are_reset_only_on_an_open_transverse_axis(
    keep_periodic: bool,
) -> None:
    """In ``equilibrium`` corner mode the face cells at the ends of a non-periodic
    transverse axis take the full equilibrium; a wrapped axis has no corners."""
    grid = (4, 5)
    solver = face_boundary_solver(
        "pressure_outlet",
        grid=grid,
        mass=1.0,
        temperature=0.2,
        corner_mode="equilibrium",
        keep_periodic=keep_periodic,
    )
    solver = lbm_solver(solver)
    fields = _near_equilibrium_fields(solver, grid)
    before = fields.dists["F"].clone()

    out = domain_boundary(solver)(solver, fields)

    known, _ = _east_face_channels(solver)
    feq = solver.equilibrium_at_observables(
        "F", out.observables, fields=out, context="test"
    )[:, :, -1, :]
    for corner in (0, 4):
        face_cell = out.dists["F"][:, :, -1, corner]
        if keep_periodic:
            assert not torch.allclose(face_cell, feq[:, :, corner])
        else:
            torch.testing.assert_close(face_cell, feq[:, :, corner])
    torch.testing.assert_close(out.dists["F"][:, known, -1, 2], before[:, known, -1, 2])


def test_pressure_outlet_with_a_pressure_takes_density_from_the_physics() -> None:
    """The face density for a prescribed pressure is the physics', at the outlet's
    temperature."""
    grid = (6, 4)
    solver = face_boundary_solver(
        "pressure_outlet",
        grid=grid,
        pressure=0.5,
        temperature=0.25,
    )
    solver = lbm_solver(solver)
    fields = _near_equilibrium_fields(solver, grid)
    temperature = torch.tensor(0.25, dtype=torch.float64)
    pressure = torch.tensor(0.5, dtype=torch.float64)

    out = domain_boundary(solver)(solver, fields)

    torch.testing.assert_close(
        out.observables["density"][:, :, -1, :],
        _stated(solver).get_density(pressure, temperature).expand(1, 1, 4),
    )


@pytest.mark.parametrize("pressure", [0.0, 0.004, -0.004])
def test_a_weakly_compressible_pressure_outlet_prescribes_the_recorded_pressure(
    pressure: float,
) -> None:
    """The physics records the pressure fluctuation about its reference, so a face at a
    prescribed pressure holds the density whose recorded pressure that is: the rest
    density at zero, not the zero density the absolute ideal gas gave."""
    grid = (6, 4)
    solver = face_boundary_solver(
        "pressure_outlet",
        grid=grid,
        case="testing/minimal_weakly",
        pressure=pressure,
    )
    solver = lbm_solver(solver)
    physics = solver.physics
    assert physics is not None
    fields = _near_equilibrium_fields(solver, grid)

    out = domain_boundary(solver)(solver, fields)

    face_density = out.observables["density"][:, :, -1, :]
    torch.testing.assert_close(
        physics.get_pressure({"density": face_density}),
        torch.full_like(face_density, pressure),
        rtol=0,
        atol=1e-12,
    )
    if pressure == 0.0:
        torch.testing.assert_close(
            face_density,
            torch.full_like(
                face_density, float(physics.physics_parameters.reference.density)
            ),
        )


def test_a_pressure_outlet_in_a_medium_holds_the_density_of_the_fluids_pressure(
    tmp_path: Path,
) -> None:
    """The cells of a medium hold the mass per bulk volume ``eps rho``, so a face that
    prescribes the pressure ``p`` of the fluid holds ``eps (rho_0 + p / c_s^2)`` in each of
    its cells: the porosity that varies along the face scales the mass cell by cell."""
    grid = (6, 4)
    porosity = (
        0.4 + 0.05 * np.arange(grid[0])[:, None] + 0.1 * np.arange(grid[1])[None, :]
    )
    pressure = 0.004
    solver = face_boundary_solver(
        "pressure_outlet",
        grid=grid,
        case="testing/minimal_weakly",
        pressure=pressure,
        overrides=(
            f"++case.porous_medium={{path: {porosity_file(tmp_path / 'porosity.h5', porosity)}}}",
        ),
    )
    solver = lbm_solver(solver)
    physics = solver.physics
    assert isinstance(physics, WeaklyCompressibleIsothermalFluids)
    fields = _near_equilibrium_fields(solver, grid)

    out = domain_boundary(solver)(solver, fields)

    face_density = out.observables["density"][:, :, -1, :]
    parameters = physics.physics_parameters
    expected = torch.as_tensor(porosity[-1]) * (
        parameters.reference.density + pressure / parameters.fluid_sound_speed**2
    )
    torch.testing.assert_close(face_density[0, 0], expected, rtol=1e-12, atol=0.0)
    torch.testing.assert_close(
        physics.get_pressure(
            {
                "density": face_density,
                "porosity": torch.as_tensor(porosity[-1]).expand_as(face_density),
            }
        ),
        torch.full_like(face_density, pressure),
        rtol=0,
        atol=1e-12,
    )


def test_a_pressure_outlet_in_a_medium_holds_the_bulk_mass_of_the_density_it_states(
    tmp_path: Path,
) -> None:
    """A face that states the density ``rho`` holds the bulk mass of that superficial
    density in each cell, ``rho - (1 - eps) rho_0``, with the porosity of the cell."""
    grid = (6, 4)
    porosity = (
        0.4 + 0.05 * np.arange(grid[0])[:, None] + 0.1 * np.arange(grid[1])[None, :]
    )
    stated = 1.003
    solver = face_boundary_solver(
        "pressure_outlet",
        grid=grid,
        case="testing/minimal_weakly",
        mass=stated,
        overrides=(
            f"++case.porous_medium={{path: {porosity_file(tmp_path / 'porosity.h5', porosity)}}}",
        ),
    )
    solver = lbm_solver(solver)
    physics = solver.physics
    assert isinstance(physics, WeaklyCompressibleIsothermalFluids)
    fields = _near_equilibrium_fields(solver, grid)

    out = domain_boundary(solver)(solver, fields)

    face_density = out.observables["density"][:, :, -1, :]
    reference = physics.physics_parameters.reference.density
    expected = stated - (1.0 - torch.as_tensor(porosity[-1])) * reference
    torch.testing.assert_close(face_density[0, 0], expected, rtol=1e-12, atol=0.0)


def _without_a_temperature(fields: Fields) -> Fields:
    """The same carrier with no ``temperature`` observable: nothing to take the interior
    mean of."""
    observables = {
        name: value
        for name, value in fields.observables.items()
        if name != "temperature"
    }
    return Fields.ephemeral(
        dists=dict(fields.dists),
        mesoscopic={},
        observables=observables,
        units="lattice",
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param("initial_condition", 0.3, id="initial-condition"),
        pytest.param("interior", 0.35, id="interior-mean"),
    ],
)
def test_a_pressure_outlet_with_no_temperature_of_its_own_takes_the_next_one(
    source: str, expected: float
) -> None:
    """
    Explicit, then the initial condition's, then the interior mean.

    A prescribed
    pressure makes the temperature that was used visible: the face density is the
    physics' `get_density` at it.
    """
    grid = (6, 4)
    solver = face_boundary_solver(
        "pressure_outlet",
        grid=grid,
        pressure=0.5,
        overrides=(
            ("++case.initial_conditions.temperature=0.3",)
            if source == "initial_condition"
            else ()
        ),
    )
    solver = lbm_solver(solver)
    populations = _near_equilibrium_fields(solver, grid).dists["F"]
    fields = lattice_fields(
        grid,
        velocity=[0.0, 0.0],
        dists=with_energy(populations),
        temperature=0.35,
    )
    pressure = torch.tensor(0.5, dtype=torch.float64)
    physics = _stated(solver)

    out = domain_boundary(solver)(solver, fields)

    torch.testing.assert_close(
        out.observables["density"][:, :, -1, :],
        physics.get_density(
            pressure, torch.tensor(expected, dtype=torch.float64)
        ).expand(1, 1, 4),
    )


def test_a_pressure_outlet_with_no_temperature_anywhere_says_what_it_needs() -> None:
    """A carrier with no temperature to average used to fall back to the physics'
    reference temperature, which resolved a number and then crashed with a bare
    ``KeyError`` when the equilibrium asked the carrier for the temperature."""
    grid = (6, 4)
    solver = face_boundary_solver("pressure_outlet", grid=grid, pressure=0.5)
    fields = _without_a_temperature(_near_equilibrium_fields(solver, grid))

    with pytest.raises(ValueError, match="needs a temperature"):
        domain_boundary(solver)(lbm_solver(solver), fields)


def _quiet_medium(
    solver: BaseSolver, grid: tuple[int, int]
) -> tuple[Fields, torch.Tensor]:
    """A medium at rest whose density differs from cell to cell, along the east face as
    well as into the grid, and the fields of it: ``F`` is the rest equilibrium of each
    cell's own density, so nothing in it moves."""
    density = torch.ones(1, 1, *grid, dtype=torch.float64)
    density[..., grid[1] // 2 :] = 1.25
    lattice = lbm_solver(solver).lattice
    assert lattice is not None and lattice.static_weights is not None
    populations = lattice.static_weights.reshape(1, -1, 1, 1) * density
    fields = lattice_fields(
        grid,
        velocity=[0.0, 0.0],
        dists=with_energy(populations),
        temperature=float(lattice.reference_temperature),
    )
    fields.observables["density"] = density.clone()
    return fields, density


def test_a_pressure_outlet_rests_at_the_physics_rest_state_cell_by_cell() -> None:
    """With no density of its own the face rests at what the physics says a quiet medium
    is at each cell, so a medium that differs along the face is left as it is: the
    density on the face is the medium's, and a fluid at rest in it is a fixed point of
    the condition (``Feq`` of each cell's own density, no velocity)."""
    grid = (6, 4)
    solver = face_boundary_solver("pressure_outlet", grid=grid)
    fields, density = _quiet_medium(solver, grid)
    with_rest_state(solver, density=density)
    before = fields.dists["F"].clone()

    out = domain_boundary(solver)(lbm_solver(solver), fields)

    torch.testing.assert_close(
        out.observables["density"][:, :, -1, :], density[:, :, -1, :]
    )
    torch.testing.assert_close(out.dists["F"], before)
    assert float(out.observables["velocity"][:, 0, -1, :].abs().max()) < 1e-12


def test_a_pressure_outlet_without_a_physics_rest_state_forces_one_density_on_the_face() -> (
    None
):
    """The contrast: the uniform default has one density for the whole face, so the same
    layered medium is pushed toward it where it differs."""
    grid = (6, 4)
    solver = face_boundary_solver("pressure_outlet", grid=grid, temperature=0.2)
    fields, density = _quiet_medium(solver, grid)

    out = domain_boundary(solver)(lbm_solver(solver), fields)

    face = out.observables["density"][:, :, -1, :]
    assert float(face.max() - face.min()) == 0.0
    assert not torch.allclose(face, density[:, :, -1, :])


def test_a_density_authored_on_the_face_wins_over_the_physics_rest_state() -> None:
    grid = (6, 4)
    solver = face_boundary_solver(
        "pressure_outlet", grid=grid, mass=2.0, temperature=0.2
    )
    fields, density = _quiet_medium(solver, grid)
    with_rest_state(solver, density=density)

    out = domain_boundary(solver)(lbm_solver(solver), fields)

    torch.testing.assert_close(
        out.observables["density"][:, :, -1, :],
        torch.full((1, 1, 4), 2.0, dtype=torch.float64),
    )


def test_a_uniform_rest_state_given_cell_by_cell_is_the_uniform_default() -> None:
    """The uniform case is the one-cell case: the same density on every cell leaves
    exactly what the initial-condition default leaves."""
    grid = (6, 4)
    solver = face_boundary_solver("pressure_outlet", grid=grid, temperature=0.2)
    solver = lbm_solver(solver)
    uniform = _near_equilibrium_fields(solver, grid)
    cell_by_cell = _near_equilibrium_fields(solver, grid)
    default = domain_boundary(solver)(solver, uniform)
    density = torch.full(
        (1, 1, *grid),
        solver.context.initial_conditions.get("density", 1.0),
        dtype=torch.float64,
    )
    with_rest_state(solver, density=density)

    out = domain_boundary(solver)(solver, cell_by_cell)

    torch.testing.assert_close(out.dists["F"], default.dists["F"], rtol=0, atol=0)
    for name in ("density", "velocity", "temperature"):
        torch.testing.assert_close(
            out.observables[name], default.observables[name], rtol=0, atol=0
        )


WEAKLY = "testing/minimal_weakly"
"""A single-population weakly compressible case: its collision time is one number."""


@pytest.mark.parametrize(
    ("side", "tau_floor", "column"),
    [
        pytest.param("high", PRESSURE_OUTLET_TAU_FLOOR, -1, id="default-floor-east"),
        pytest.param("low", 0.7, 0, id="stated-floor-west"),
    ],
)
def test_a_pressure_outlet_stiffens_the_collision_of_its_own_face_nodes_only(
    side: str, tau_floor: float, column: int
) -> None:
    """The wrapper's relaxation-time floor is the outlet's ``tau_floor`` on the face's
    column of nodes and zero everywhere else."""
    grid = (6, 4)
    solver = face_boundary_solver(
        "pressure_outlet",
        grid=grid,
        side=side,
        case=WEAKLY,
        mass=1.0,
        tau_floor=tau_floor,
    )
    wrapper = lbm_solver(solver).boundary_conditions
    assert wrapper is not None

    expected = torch.zeros(1, 1, *grid, dtype=torch.float64)
    expected[..., column, :] = tau_floor
    assert wrapper.tau_floor is not None
    torch.testing.assert_close(wrapper.tau_floor, expected, rtol=0, atol=0)


def test_a_face_that_does_not_stiffen_its_nodes_leaves_the_collision_alone() -> None:
    solver = face_boundary_solver("neuman", grid=(6, 4), case=WEAKLY)
    wrapper = lbm_solver(solver).boundary_conditions

    assert wrapper is not None
    assert wrapper.tau_floor is None


def test_the_collision_runs_at_the_floor_on_the_face_node_and_at_the_physics_tau_beside_it() -> (
    None
):
    """What the collision reads is ``max(tau, tau_floor)`` on the face's nodes and the
    physics' ``tau`` on the others; a floor under the physics' ``tau`` changes
    nothing."""
    grid = (6, 4)
    solver = face_boundary_solver(
        "pressure_outlet", grid=grid, case=WEAKLY, mass=1.0, tau_floor=0.7
    )
    solver = lbm_solver(solver)
    physics = solver.physics
    assert physics is not None
    tau = float(physics.get_collision_time_scale())
    assert tau < 0.7

    with solver_units(solver):
        fields = solver.make_fields(
            observables={
                "density": torch.ones(1, 1, *grid, dtype=torch.float64),
                "velocity": torch.zeros(1, 2, *grid, dtype=torch.float64),
                "temperature": torch.full(
                    (1, 1, *grid), 1.0 / 3.0, dtype=torch.float64
                ),
            },
            units="lattice",
        )
        fields = solver.seed_populations_from_observables(fields)
        fields = solver.compute_equilibrium_populations(fields)
        solver.collide(fields)

    time_scale = fields.mesoscopic["time_scale"].expand(1, 1, *grid)
    torch.testing.assert_close(
        time_scale[..., -1, :], torch.full((1, 1, 4), 0.7, dtype=torch.float64)
    )
    torch.testing.assert_close(
        time_scale[..., :-1, :], torch.full((1, 1, 5, 4), tau, dtype=torch.float64)
    )


def test_the_energy_population_is_extrapolated_the_same_way() -> None:
    """With an energy population the face rebuilds ``G`` as it does ``F``: the face's
    equilibrium plus the interior's departure from its own."""
    grid = (6, 4)
    solver = face_boundary_solver(
        "pressure_outlet",
        grid=grid,
        mass=1.25,
        temperature=0.2,
        corner_mode="face",
    )
    solver = lbm_solver(solver)
    fields = _varied_fields(solver, grid)
    generator = torch.Generator().manual_seed(5)
    weights = solver.lattice.static_weights.reshape(1, -1, 1, 1)
    fields.dists["G"] = weights * (
        1.0
        + 0.05
        * torch.rand(
            1, weights.shape[1], *grid, generator=generator, dtype=torch.float64
        )
    )
    before = fields.dists["G"].clone()

    out = domain_boundary(solver)(solver, fields)

    known, unknown = _east_face_channels(solver)
    geq = solver.equilibrium_at_observables(
        "G", out.observables, fields=out, context="test"
    )
    torch.testing.assert_close(out.dists["G"][:, known, -1, :], before[:, known, -1, :])
    for a in unknown.tolist():
        torch.testing.assert_close(
            out.dists["G"][:, a, -1, :],
            geq[:, a, -1, :] + before[:, a, -2, :] - geq[:, a, -2, :],
        )
