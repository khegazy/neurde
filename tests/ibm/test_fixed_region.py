# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The fixed-equilibrium solid region (`...walls.conditions.fixed_region`): its cells
are overwritten with a prescribed state and the solver's own equilibrium of it."""

from __future__ import annotations

from typing import Literal

import pytest
import torch
from neurde.ibm.fixed_region import (
    FixedEquilibriumRegion,
    VelocitySpec,
)
from neurde.ibm.markers import rigid_rotation_velocity_field
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from tests.support.assertions import narrow
from tests.support.ibm import lattice_fields
from tests.support.obstacles import cylinder
from tests.support.solvers import solver_for

GRID = (16, 16)
DT = torch.float64


def _compressible_solver() -> BaseSolver:
    return solver_for(
        "testing/minimal_compressible", "case.discretization.spatial.grid=[16,16]"
    )


def _equilibria_of(solver: BaseSolver):  # noqa: ANN202
    """The solver's own equilibria as the manager hands them to a region."""
    return lambda label: kinetic_solver_of(solver).equilibria[label]


def _rotation() -> torch.Tensor:
    return rigid_rotation_velocity_field(
        spatial_grid=GRID, center=[8.0, 8.0], omega=1.0, device=torch.device("cpu")
    )


@pytest.mark.parametrize(
    "velocity",
    [
        pytest.param([0.04, -0.01], id="per-component"),
        pytest.param("rotation", id="eulerian-field"),
    ],
)
def test_region_writes_its_velocity_and_the_equilibrium_of_it_on_its_cells(
    velocity: VelocitySpec | Literal["rotation"],
) -> None:
    solver = _compressible_solver()
    obstacle = cylinder([8, 8], 3, grid=GRID)
    spec = _rotation() if velocity == "rotation" else velocity
    region = FixedEquilibriumRegion(
        mask=obstacle.mask,
        device=torch.device("cpu"),
        dtype=DT,
        mass_observable="density",
        energy="G",
        density=1.0,
        temperature=0.2,
        velocity=spec,
    )
    fields = lattice_fields(
        GRID,
        velocity=[0.0, 0.0],
        dists={"F": torch.ones(1, 9, *GRID, dtype=DT)},
    )

    region.apply(fields, equilibrium_for=_equilibria_of(solver), dist_labels=("F",))

    inside = fields.observables["velocity"][:, :, obstacle.mask]
    if velocity == "rotation":
        expected = narrow(spec, torch.Tensor)[:, obstacle.mask].unsqueeze(0)
    else:
        expected = torch.tensor(velocity, dtype=DT).reshape(1, 2, 1).expand_as(inside)
    torch.testing.assert_close(inside, expected)
    assert (
        float(fields.observables["velocity"][:, :, ~obstacle.mask].abs().max()) == 0.0
    )
    feq = kinetic_solver_of(solver).equilibrium_at_observables(
        "F", fields.observables, fields=fields, context="test"
    )
    torch.testing.assert_close(
        fields.dists["F"][:, :, obstacle.mask], feq[:, :, obstacle.mask]
    )
    assert float(fields.dists["F"][:, :, ~obstacle.mask].min()) == 1.0


def test_region_with_no_temperature_leaves_the_fluid_temperature_alone() -> None:
    solver = solver_for(
        "testing/minimal_weakly", "case.discretization.spatial.grid=[16,16]"
    )
    obstacle = cylinder([8, 8], 3, grid=GRID)
    region = FixedEquilibriumRegion(
        mask=obstacle.mask,
        device=torch.device("cpu"),
        dtype=DT,
        mass_observable="density",
        energy=None,
        density=1.0,
        velocity=0.0,
    )
    fields = lattice_fields(
        GRID, velocity=[0.0, 0.0], dists={"F": torch.zeros(1, 9, *GRID, dtype=DT)}
    )

    region.apply(fields, equilibrium_for=_equilibria_of(solver), dist_labels=("F",))

    feq = kinetic_solver_of(solver).equilibrium_at_observables(
        "F", fields.observables, fields=fields, context="test"
    )
    torch.testing.assert_close(
        fields.dists["F"][:, :, obstacle.mask], feq[:, :, obstacle.mask]
    )
    assert float(fields.dists["F"][:, :, ~obstacle.mask].abs().max()) == 0.0
    torch.testing.assert_close(
        fields.observables["temperature"],
        torch.full_like(fields.observables["density"], 0.2),
    )


def test_region_leaves_an_isothermal_physics_scalar_temperature_alone() -> None:
    """A blanked IBM region always carries a temperature; an isothermal physics'
    temperature is one scalar the solver hands over, not a field to write."""
    solver = solver_for(
        "testing/minimal_weakly", "case.discretization.spatial.grid=[16,16]"
    )
    obstacle = cylinder([8, 8], 3, grid=GRID)
    region = FixedEquilibriumRegion(
        mask=obstacle.mask,
        device=torch.device("cpu"),
        dtype=DT,
        mass_observable="density",
        energy=None,
        density=1.0,
        temperature=1.0,
        velocity=0.0,
    )
    fields = lattice_fields(
        GRID, velocity=[0.0, 0.0], dists={"F": torch.zeros(1, 9, *GRID, dtype=DT)}
    )
    scalar = torch.full((1, 1, 1, 1), 0.2, dtype=DT)
    fields.observables["temperature"] = scalar

    region.apply(fields, equilibrium_for=_equilibria_of(solver), dist_labels=("F",))

    assert fields.observables["temperature"].shape == scalar.shape
    assert float(fields.dists["F"][:, :, obstacle.mask].abs().max()) > 0.0


def test_region_stays_differentiable_in_the_state_around_it() -> None:
    solver = _compressible_solver()
    obstacle = cylinder([8, 8], 3, grid=GRID)
    region = FixedEquilibriumRegion(
        mask=obstacle.mask,
        device=torch.device("cpu"),
        dtype=DT,
        mass_observable="density",
        energy="G",
        density=1.0,
        temperature=0.2,
        velocity=0.0,
    )
    generator = torch.Generator().manual_seed(0)
    density = (1.0 + 0.05 * torch.rand(1, 1, *GRID, generator=generator)).to(DT)
    dist_f = torch.rand(1, 9, *GRID, generator=generator, dtype=DT)
    for leaf in (density, dist_f):
        leaf.requires_grad_(True)
    fields = lattice_fields(GRID, velocity=[0.0, 0.0], dists={"F": dist_f})
    fields.observables["density"] = density

    out = region.apply(
        fields, equilibrium_for=_equilibria_of(solver), dist_labels=("F",)
    )
    (out.dists["F"].sum() + out.observables["density"].sum()).backward()

    assert density.grad is not None
    assert out.dists["F"].grad_fn is not None


def test_region_writes_the_mass_observable_of_the_physics_and_not_a_density() -> None:
    obstacle = cylinder([8, 8], 3, grid=GRID)
    region = FixedEquilibriumRegion(
        mask=obstacle.mask,
        device=torch.device("cpu"),
        dtype=DT,
        mass_observable="height",
        energy=None,
        density=2.0,
    )
    fields = lattice_fields(GRID, velocity=[0.0, 0.0], dists={})
    fields.observables["height"] = torch.ones(1, 1, *GRID, dtype=DT)
    fields.observables["density"] = torch.ones(1, 1, *GRID, dtype=DT)

    region.apply(
        fields,
        equilibrium_for=_equilibria_of(_compressible_solver()),
        dist_labels=(),
    )

    height = fields.observables["height"]
    torch.testing.assert_close(
        height[:, :, obstacle.mask], torch.full_like(height[:, :, obstacle.mask], 2.0)
    )
    assert float(height[:, :, ~obstacle.mask].min()) == 1.0
    assert float(fields.observables["density"].max()) == 1.0


def _held_temperature(
    energy: str | None, held_dists: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    obstacle = cylinder([8, 8], 3, grid=GRID)
    region = FixedEquilibriumRegion(
        mask=obstacle.mask,
        device=torch.device("cpu"),
        dtype=DT,
        mass_observable="density",
        energy=energy,
        temperature=0.5,
    )
    fields = lattice_fields(GRID, velocity=[0.0, 0.0], dists=held_dists)
    fields.observables["temperature"] = torch.ones(1, 1, *GRID, dtype=DT)
    region.apply(
        fields,
        equilibrium_for=_equilibria_of(_compressible_solver()),
        dist_labels=(),
    )
    return fields.observables["temperature"], obstacle.mask


def test_region_writes_the_temperature_when_its_energy_population_is_not_named_g() -> (
    None
):
    held = {"E": torch.zeros(1, 9, *GRID, dtype=DT)}

    temperature, mask = _held_temperature("E", held)

    torch.testing.assert_close(
        temperature[:, :, mask], torch.full_like(temperature[:, :, mask], 0.5)
    )
    assert float(temperature[:, :, ~mask].max()) == 1.0


@pytest.mark.parametrize(
    ("energy", "held"),
    [
        pytest.param(None, {"G": torch.zeros(1, 9, *GRID, dtype=DT)}, id="no-energy"),
        pytest.param("E", {"G": torch.zeros(1, 9, *GRID, dtype=DT)}, id="not-held"),
    ],
)
def test_region_leaves_the_temperature_when_the_physics_has_no_energy_population_held(
    energy: str | None, held: dict[str, torch.Tensor]
) -> None:
    temperature, _ = _held_temperature(energy, held)

    assert float(temperature.min()) == 1.0 == float(temperature.max())


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        pytest.param([0.25], [0.25, 0.25], id="one-component"),
        pytest.param([0.25, -0.5], [0.25, -0.5], id="per-component"),
    ],
)
def test_region_writes_a_velocity_that_a_tensor_gives_as_the_same_numbers_as_a_list(
    given: list[float], expected: list[float]
) -> None:
    obstacle = cylinder([8, 8], 3, grid=GRID)
    region = FixedEquilibriumRegion(
        mask=obstacle.mask,
        device=torch.device("cpu"),
        dtype=DT,
        mass_observable="density",
        energy=None,
        velocity=torch.tensor(given, dtype=DT),
    )
    fields = lattice_fields(GRID, velocity=[0.0, 0.0], dists={})

    region.apply(
        fields,
        equilibrium_for=_equilibria_of(_compressible_solver()),
        dist_labels=(),
    )

    inside = fields.observables["velocity"][:, :, obstacle.mask]
    torch.testing.assert_close(
        inside, torch.tensor(expected, dtype=DT).reshape(1, 2, 1).expand_as(inside)
    )
