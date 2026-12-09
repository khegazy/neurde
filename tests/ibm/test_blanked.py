# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Blanked immersed obstacles: the solid interior is a fixed-state reservoir
(neurde/solver/lbm/continuum_ibm_manager.py, neurde/ibm/blanked.py), read
off a real solver's manager."""

from __future__ import annotations

import pytest
import torch
from neurde.fields import Fields
from neurde.ibm.blanked import (
    apply_blanked_populations_from_equilibrium,
    refresh_blanked_region_mask_and_velocity,
    return_blanked_mass_to_fluid_observables,
)
from neurde.ibm.delta import get_delta_kernel
from neurde.ibm.forcing import multi_direct_surface_force
from neurde.ibm.manager import ContinuumIBMManager
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.finite_volume.physics.compressible_fluids import (
    FiniteVolumeCompressibleFluids,
)
from tests.support.assertions import present
from tests.support.ibm import (
    cylinder_ibm_solver,
    ibm_manager,
    lattice_fields,
    lbm_ibm_manager,
    quiescent_cylinder_solver,
)

GRID = (32, 32)
CENTER = (16.0, 16.0)


def _ones(*labels: str) -> dict[str, torch.Tensor]:
    return {label: torch.ones(1, 9, *GRID, dtype=torch.float64) for label in labels}


def test_blanked_force_is_zero_inside_and_keeps_the_lagrangian_total() -> None:
    """Two-sided delta puts about half the force on the solid; the redistribution moves
    it to the fluid, so the solid is clean and ``sum F`` is what the markers asked
    for."""
    solver = cylinder_ibm_solver(grid=GRID)
    manager = lbm_ibm_manager(solver)
    obstacle = manager.obstacles[0]
    fields = lattice_fields(GRID, velocity=[0.05, 0.0])
    mask = manager.blanked_solid_mask()
    assert mask is not None and bool(mask.any())

    force, _ = manager.assemble_sources(fields, include_energy=False)

    assert force is not None
    raw, _, _ = multi_direct_surface_force(
        fields.observables["velocity"],
        fields.observables["density"],
        present(obstacle.positions),
        present(obstacle.delta_s),
        torch.zeros(1, 2, present(obstacle.positions).shape[0], dtype=torch.float64),
        kernel=get_delta_kernel(obstacle.ibm.delta),
        stiffness=obstacle.ibm.stiffness,
        acceleration=obstacle.ibm.acceleration,
        force_iterations=obstacle.ibm.force_iterations,
    )
    assert float(force[0, 0][mask].abs().max()) == 0.0
    assert float(force.abs().sum()) > 0.0
    torch.testing.assert_close(
        force.sum(dim=(0, 2, 3)), raw.sum(dim=(0, 2, 3)), rtol=1e-10, atol=1e-12
    )


def test_blanked_cells_are_overwritten_with_the_fixed_state() -> None:
    solver = cylinder_ibm_solver(grid=GRID)
    manager = lbm_ibm_manager(solver)
    region = manager.obstacles[0].fixed_region
    assert region is not None
    fields = lattice_fields(GRID, velocity=[0.05, 0.0], dists=_ones("F", "G"))

    out = manager.apply_blanked_post_stream(kinetic_solver_of(solver), fields)

    density = out.dists["F"][:, :, region.mask].sum(dim=1)
    torch.testing.assert_close(
        density,
        torch.full_like(density, float(present(region.density))),
        rtol=1e-10,
        atol=1e-10,
    )
    inside = out.observables["velocity"][:, :, region.mask]
    torch.testing.assert_close(inside, torch.zeros_like(inside))
    outside = out.observables["velocity"][:, 0][:, ~region.mask]
    assert float(outside.abs().max()) > 0.0


def test_blanked_default_shrink_leaves_a_live_rim() -> None:
    """``blanked_shrink = 1`` blanks the deep interior only, for impermeability."""
    solver = cylinder_ibm_solver(grid=GRID)
    manager = lbm_ibm_manager(solver)
    obstacle = manager.obstacles[0]
    blanked = manager.blanked_solid_mask()
    full = obstacle.geometry.mask
    assert blanked is not None

    assert obstacle.ibm.blanked_shrink == 1.0
    assert int(blanked.sum()) < int(full.sum())
    assert bool((full & blanked).equal(blanked))  # blanked is inside the full solid
    assert bool((full & ~blanked).any())  # and the rim is not


def _fluid_shell(solid: torch.Tensor) -> torch.Tensor:
    """Fluid cells with a solid face-neighbour on the periodic grid."""
    touching = torch.zeros_like(solid)
    for axis in range(solid.ndim):
        touching |= solid.roll(1, dims=axis) | solid.roll(-1, dims=axis)
    return ~solid & touching


def _overweight_solid(
    manager: ContinuumIBMManager, *, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Populations at the fixed density with the blanked cells at twice the weight."""
    region = manager.obstacles[0].fixed_region
    assert region is not None
    density = float(present(region.density))
    fluid = torch.full((1, 9, *GRID), density / 9.0, dtype=torch.float64)
    solid = fluid.clone()
    solid[:, :, region.mask] = 2.0 * density / 9.0
    return solid * scale, fluid


def test_blanked_mass_return_conserves_the_domain_sum() -> None:
    """Streaming excess in the solid is returned to the fluid shell before the
    overwrite."""
    solver = cylinder_ibm_solver(grid=GRID)
    manager = lbm_ibm_manager(solver)
    region = manager.obstacles[0].fixed_region
    assert region is not None
    populations, _ = _overweight_solid(manager, scale=1.0)
    before = float(populations.sum())
    fields = lattice_fields(
        GRID,
        velocity=[0.0, 0.0],
        dists={"F": populations.clone(), "G": populations.clone()},
    )
    fields.observables["density"] = populations.sum(dim=1, keepdim=True)

    out = manager.apply_blanked_post_stream(kinetic_solver_of(solver), fields)

    assert before > populations.numel() / 9.0 * float(present(region.density))
    assert abs(float(out.dists["F"].sum()) - before) < 1e-10
    restored = out.dists["F"][:, :, region.mask].sum(dim=1)
    torch.testing.assert_close(
        restored,
        torch.full_like(restored, float(present(region.density))),
        atol=1e-10,
        rtol=0.0,
    )


def test_blanked_mass_return_scales_g_with_f() -> None:
    """Dual population: the shell's mass return must scale G with F, or ``T ~ E/rho`` crashes."""
    solver = cylinder_ibm_solver(grid=GRID)
    manager = lbm_ibm_manager(solver)
    region = manager.obstacles[0].fixed_region
    assert region is not None
    f_pops, _ = _overweight_solid(manager, scale=1.0)
    g_pops = 2.0 * f_pops
    shell = _fluid_shell(region.mask)
    fields = lattice_fields(
        GRID,
        velocity=[0.0, 0.0],
        dists={"F": f_pops.clone(), "G": g_pops.clone()},
    )
    density = f_pops.sum(dim=1, keepdim=True)
    fields.observables["density"] = density.clone()

    out = manager.apply_blanked_post_stream(kinetic_solver_of(solver), fields)

    after = out.dists["F"].sum(dim=1, keepdim=True)
    gained = shell & (after[0, 0] > density[0, 0] + 1e-12)
    assert bool(gained.any())
    torch.testing.assert_close(
        out.dists["F"][0, 0][gained] / f_pops[0, 0][gained],
        out.dists["G"][0, 0][gained] / g_pops[0, 0][gained],
        rtol=1e-10,
        atol=1e-12,
    )


def test_blanked_wall_velocity_is_a_vector_not_isotropic() -> None:
    """An obstacle moving at ``(U, 0)`` writes ``(U, 0)`` on its solid cells, not ``(U,
    U)``."""
    solver = cylinder_ibm_solver(grid=GRID)
    manager = lbm_ibm_manager(solver)
    obstacle = manager.obstacles[0]
    obstacle.wall_velocity = torch.tensor([0.05, 0.0], dtype=torch.float64)
    manager.rebuild_markers(obstacle)
    assert obstacle.fixed_region is not None
    assert obstacle.fixed_region.velocity == [0.05, 0.0]
    fields = lattice_fields(GRID, velocity=[0.0, 0.0], dists=_ones("F", "G"))

    out = manager.apply_blanked_post_stream(kinetic_solver_of(solver), fields)

    inside = out.observables["velocity"][:, :, obstacle.fixed_region.mask]
    torch.testing.assert_close(inside[0, 0], torch.full_like(inside[0, 0], 0.05))
    torch.testing.assert_close(inside[0, 1], torch.zeros_like(inside[0, 1]))


def test_blanked_rotation_writes_omega_cross_r_on_the_solid() -> None:
    """A spinning obstacle's solid cells carry ``omega x r`` about its centre."""
    omega = 0.1
    solver = cylinder_ibm_solver(
        grid=GRID, ibm=[f"angular_velocity={omega}", "weight_calibration=none"]
    )
    manager = lbm_ibm_manager(solver)
    obstacle = manager.obstacles[0]
    assert obstacle.fixed_region is not None
    field = obstacle.fixed_region.velocity
    assert isinstance(field, torch.Tensor)
    xs, ys = torch.meshgrid(
        torch.arange(GRID[0], dtype=torch.float64),
        torch.arange(GRID[1], dtype=torch.float64),
        indexing="ij",
    )
    expected = torch.stack([-omega * (ys - CENTER[1]), omega * (xs - CENTER[0])])

    torch.testing.assert_close(
        field[:, obstacle.fixed_region.mask],
        expected[:, obstacle.fixed_region.mask],
        atol=1e-12,
        rtol=0.0,
    )
    assert float(field[:, 16, 16].abs().max()) < 1e-12


def test_a_blanked_region_defaults_to_unit_density_and_temperature_when_the_reference_is_empty() -> (
    None
):
    solver = quiescent_cylinder_solver(24, interior="blanked", radius=3.0)

    (obstacle,) = ibm_manager(solver).obstacles

    assert obstacle.fixed_region is not None
    assert obstacle.fixed_region.density == 1.0
    assert obstacle.fixed_region.temperature == 1.0


def test_blanked_populations_are_reset_to_their_own_equilibria() -> None:
    """Each population of the solver's model takes the equilibrium the model names for
    it inside the solid, and nothing outside (``ft`` from ``feq``, ``gt`` from ``geq``,
    not one from the other)."""
    populations = FiniteVolumeCompressibleFluids.populations
    shape = (1, 4, 3, 3)
    generator = torch.Generator().manual_seed(5)
    dists = {
        name: torch.rand(shape, generator=generator, dtype=torch.float64)
        for population in populations.populations
        for name in (population.label, population.equilibrium)
    }
    before = {name: tensor.clone() for name, tensor in dists.items()}
    fields = Fields.ephemeral(dists=dists)
    solid = torch.zeros(1, 1, 3, 3, dtype=torch.bool)
    solid[..., 1, :] = True

    apply_blanked_populations_from_equilibrium(
        fields, populations=populations, solid_mask=solid
    )

    for population in populations.populations:
        label, equilibrium = population.label, population.equilibrium
        assert torch.equal(fields.dists[equilibrium], before[equilibrium])
        assert torch.equal(
            fields.dists[label][..., 1, :], before[equilibrium][..., 1, :]
        )
        assert torch.equal(fields.dists[label][..., 0, :], before[label][..., 0, :])
        assert torch.equal(fields.dists[label][..., 2, :], before[label][..., 2, :])


def test_a_refreshed_blanked_region_solves_the_cells_of_its_new_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An obstacle that moves hands its region a new mask; the cells the reservoir is
    solved on are the new mask's, not the ones the region was first built with."""
    manager = lbm_ibm_manager(cylinder_ibm_solver(grid=GRID))
    obstacle = manager.obstacles[0]
    assert obstacle.fixed_region is not None
    first = obstacle.fixed_region.cells.mask
    shifted = first.roll(5, dims=0)
    monkeypatch.setattr(obstacle.geometry, "interior_mask", lambda *_, **__: shifted)

    refresh_blanked_region_mask_and_velocity(manager, obstacle)

    assert obstacle.fixed_region is not None
    assert not torch.equal(first, shifted)
    assert torch.equal(obstacle.fixed_region.cells.mask, shifted)


def test_a_refreshed_blanked_region_is_the_interior_at_the_blanked_shrink(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = lbm_ibm_manager(cylinder_ibm_solver(grid=GRID))
    obstacle = manager.obstacles[0]
    asked: list[float] = []
    interior = obstacle.geometry.interior_mask

    def spy(shrink: float) -> torch.Tensor:
        asked.append(shrink)
        return interior(shrink)

    monkeypatch.setattr(obstacle.geometry, "interior_mask", spy)

    refresh_blanked_region_mask_and_velocity(manager, obstacle)

    assert asked == [obstacle.ibm.blanked_shrink]
    assert obstacle.fixed_region is not None
    assert torch.equal(obstacle.fixed_region.cells.mask, interior(1.0))


def test_a_blanked_region_with_no_interior_cell_is_the_whole_solid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A body thinner than the shrink has no deep cell, so the region is its whole
    solid."""
    manager = lbm_ibm_manager(cylinder_ibm_solver(grid=GRID))
    obstacle = manager.obstacles[0]
    monkeypatch.setattr(
        obstacle.geometry,
        "interior_mask",
        lambda shrink: torch.zeros_like(obstacle.geometry.mask),
    )

    refresh_blanked_region_mask_and_velocity(manager, obstacle)

    assert obstacle.fixed_region is not None
    assert torch.equal(obstacle.fixed_region.cells.mask, obstacle.geometry.mask)


def test_an_ibm_manager_with_no_blanked_obstacle_has_the_unit_target_density() -> None:
    solver = quiescent_cylinder_solver(24, interior="fluid", radius=3.0)
    manager = ibm_manager(solver)

    assert manager.blanked_regions() == []
    assert manager.blanked_target_density(kinetic_solver_of(solver)) == 1.0


def test_the_mass_return_writes_the_sanitized_density_when_no_mass_returns() -> None:
    """A nonfinite solid density becomes the target even where the excess is zero, and a
    nonfinite fluid density stays, so that the trial gate still sees it."""
    solver = cylinder_ibm_solver(grid=GRID)
    manager = ibm_manager(solver)
    region = present(manager.obstacles[0].fixed_region)
    target = float(present(region.density))
    fields = lattice_fields(GRID, velocity=[0.0, 0.0], density=target)
    density = fields.observables["density"]
    solid_cell = tuple(int(i) for i in region.mask.nonzero()[0])
    fluid_cell = tuple(int(i) for i in (~region.mask).nonzero()[0])
    density[(0, 0, *solid_cell)] = float("nan")
    density[(0, 0, *fluid_cell)] = float("nan")

    return_blanked_mass_to_fluid_observables(
        manager, fields, solid_mask=region.mask, rho_target=target
    )

    written = fields.observables["density"]
    assert float(written[(0, 0, *solid_cell)]) == target
    assert bool(torch.isnan(written[(0, 0, *fluid_cell)]))
