# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The finite-volume continuum-IBM manager (`neurde/solver/finite_volume/continuum_ibm_manager.py`)."""

from __future__ import annotations

import torch
from neurde.config.common.obstacles import ContinuumIBMSpec
from neurde.ibm.context import (
    IBMSetupContext,
)
from neurde.ibm.manager import ContinuumIBMManager
from neurde.obstacles.immersed import ContinuumIBMObstacle
from neurde.solver.finite_volume.continuum_ibm_manager import (
    FiniteVolumeContinuumIBMManager,
)
from neurde.solver.finite_volume.forcing.staging import assemble_merged_grid_sources
from tests.support.assertions import present
from tests.support.cases import compose_case
from tests.support.contexts import CPU64
from tests.support.fields import uniform_fields
from tests.support.finite_volume_solver import ensure_trial_clock, finite_volume_solver
from tests.support.ibm import ibm_manager, quiescent_cylinder_solver, solid_mask
from tests.support.obstacles import cylinder
from tests.support.solvers import build_finite_volume, fresh_solver_for
from tests.support.units import units_table


def test_manager_setup_allows_thermal_without_g_carrier():
    obstacle = ContinuumIBMObstacle(
        geometry=cylinder([10, 10], 3.0, grid=(32, 32)),
        control_id="b",
        ibm=ContinuumIBMSpec(
            thermal="isothermal", interior="fluid", wall_temperature=0.5
        ),
    )
    mgr = ContinuumIBMManager([obstacle], CPU64)
    ctx = IBMSetupContext(
        dist_labels=("ft", "gt"),
        mass_observable="density",
        energy_label="gt",
        physics_name="CompressibleFluidsPhysics",
        domain_decomposition=None,
        units=units_table("lattice"),
    )
    mgr.setup(ctx)
    assert obstacle.prescribed_temperature == 0.5


def test_finite_volume_manager_creates_blanked_fixed_region() -> None:
    solver = finite_volume_solver(fresh_solver_for("ibm/cylinder_finite_volume"))
    manager = solver.obstacles.immersed
    assert isinstance(manager, FiniteVolumeContinuumIBMManager)

    (obstacle,) = manager.obstacles

    assert obstacle.ibm.interior == "blanked"
    assert obstacle.fixed_region is not None
    assert obstacle.fixed_region.mask.any()


def test_finite_volume_ibm_obstacle_sits_at_yaml_center() -> None:
    """``center: [cx, cy]`` in the case YAML is tensor index ``[cx, cy]``."""
    run_cfg = compose_case("ibm/cylinder_finite_volume")
    solver = build_finite_volume(run_cfg)
    manager = ibm_manager(solver)
    (obstacle,) = manager.obstacles
    solid = solid_mask(manager, obstacle)

    assert tuple(solid.shape) == (500, 300)
    assert bool(solid[250, 150])
    assert not bool(solid[150, 250])
    center = present(obstacle.positions).mean(dim=0)
    torch.testing.assert_close(
        center, center.new_tensor([250.0, 150.0]), atol=0.5, rtol=0.0
    )


def test_a_stationary_obstacle_in_a_quiescent_gas_exerts_no_force_and_leaves_finite_observables() -> (
    None
):
    """The assembled body force is exactly zero and the blanked reservoir is held."""
    solver = quiescent_cylinder_solver(32, interior="blanked", thermal="t_passive")
    solver = finite_volume_solver(solver)
    (obstacle,) = ibm_manager(solver).obstacles
    obstacle.wall_velocity = torch.zeros(2, dtype=torch.float64)
    assert obstacle.fixed_region is not None
    assert obstacle.fixed_region.density == 1.0
    assert obstacle.fixed_region.temperature == 1.0

    fields = uniform_fields(solver)
    ensure_trial_clock(solver, fields)
    merged = assemble_merged_grid_sources(solver, fields, dt=1e-3)
    assert float(merged["momentum"].abs().max()) == 0.0

    reservoir = obstacle.fixed_region.mask
    with torch.no_grad():
        for _ in range(4):
            result = solver.step(fields)
            fields = result.fields
            assert result.accepted
            assert torch.isfinite(fields.observables["density"]).all()
            assert torch.isfinite(fields.observables["velocity"]).all()
            torch.testing.assert_close(
                fields.observables["density"][0, 0][reservoir],
                torch.ones(int(reservoir.sum()), dtype=solver.numeric.dtype),
            )
            torch.testing.assert_close(
                fields.observables["velocity"][0][:, reservoir],
                torch.zeros(2, int(reservoir.sum()), dtype=solver.numeric.dtype),
            )
            # The blanked populations are re-equilibrated, not left as Grad negatives.
            assert (fields.dists["ft"][0][:, reservoir] >= 0).all()
            assert (fields.dists["gt"][0][:, reservoir] >= 0).all()
            torch.testing.assert_close(
                fields.dists["ft"][0][:, reservoir],
                fields.dists["feq"][0][:, reservoir],
            )


def test_a_step_writes_the_fixed_state_into_the_blanked_cells_and_their_equilibria() -> (
    None
):
    """The step script runs the immersed-obstacle fills after the post-advect equilibria:
    the blanked cells hold the obstacle's fixed density, with populations re-equilibrated to
    it."""
    solver = quiescent_cylinder_solver(32, interior="blanked", thermal="t_passive")
    solver = finite_volume_solver(solver)
    (obstacle,) = ibm_manager(solver).obstacles
    assert obstacle.fixed_region is not None
    obstacle.fixed_region.density = 1.3
    reservoir = obstacle.fixed_region.mask
    fields = uniform_fields(solver)
    ensure_trial_clock(solver, fields)

    with torch.no_grad():
        result = solver.step(fields)

    fields = result.fields
    assert result.accepted
    density = fields.observables["density"][0, 0][reservoir]
    torch.testing.assert_close(density, torch.full_like(density, 1.3))
    torch.testing.assert_close(
        fields.dists["ft"][0][:, reservoir], fields.dists["feq"][0][:, reservoir]
    )
