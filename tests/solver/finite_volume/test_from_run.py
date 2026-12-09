# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Building a finite-volume solver (`FiniteVolumeSolver.from_run`): the case's discretization and physics
reach the solver."""

from __future__ import annotations

import pytest
import torch
from neurde.config.components.solver import FiniteVolumeSolverConfig
from neurde.grid import SpatialGrid
from neurde.kinetic.contracts import GradPopulationContract
from neurde.solver.finite_volume.run_validation import AbortControls
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from pydantic import ValidationError
from tests.support.cases import compose_case, solver_config_of
from tests.support.fields import initial_fields, uniform_fields
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import build_finite_volume, solver_for

RAW_SOD = "testing/finite_volume_raw_sod"
DUAL_LATTICE = (
    "++case.physics.population_lattices.g.type=D2Q9",
    "++case.physics.population_lattices.g.shifts=[0.0,0.0]",
    "++case.physics.population_lattices.g.use_static_weights=true",
)


def test_a_finite_volume_case_builds_the_finite_volume_solver() -> None:
    run_cfg = compose_case("sod/default")
    assert run_cfg.case.solver.type == "finite_volume"
    assert run_cfg.case.physics.type == "compressible_fluids"

    solver = finite_volume_solver(solver_for("sod/default"))

    assert type(solver) is FiniteVolumeSolver
    assert solver.physics is not None


def test_the_physics_parameters_reach_the_solver() -> None:
    solver = finite_volume_solver(solver_for("sod/default"))
    parameters = solver.physics.physics_parameters

    assert float(parameters.specific_heat_ratio) == pytest.approx(1.4)
    assert float(parameters.prandtl) == pytest.approx(0.71)
    assert float(parameters.dynamic_viscosity) == pytest.approx(1e-5)
    assert solver.kinetics.Cv == pytest.approx(
        float(solver.kinetics.thermodynamics.heat_capacity)
    )


def test_the_composed_cfl_number_is_the_one_the_solver_adapts_from() -> None:
    run_cfg = compose_case("sod/default")
    solver = finite_volume_solver(solver_for("sod/default"))

    assert solver.step_policy.cfl_base == pytest.approx(
        solver_config_of(run_cfg, FiniteVolumeSolverConfig).cfl
    )
    assert solver.step_policy.cfl == solver.step_policy.cfl_base


def test_the_discretization_sets_the_grid_the_solver_steps_on() -> None:
    solver = finite_volume_solver(
        solver_for("sod/default", "case.discretization.spatial.grid=[32]")
    )

    assert solver.context.grid.counts == (32,)


def test_the_context_carries_the_global_grid_of_the_discretization() -> None:
    solver = solver_for("sod/default", "case.discretization.spatial.grid=[16]")

    assert solver.context.grid.counts == (16,)
    assert isinstance(solver.context.grid, SpatialGrid)


def test_the_default_lattice_map_is_one_lattice_for_both_populations() -> None:
    run_cfg = compose_case("sod/default", ["case.discretization.spatial.grid=[16]"])
    solver = solver_for("sod/default", "case.discretization.spatial.grid=[16]")
    solver = finite_volume_solver(solver)

    assert solver.kinetics.lattice_map.is_single
    assert solver.kinetics.lattice_for(GradPopulationContract.F) is solver.lattice
    assert solver.kinetics.lattice_for(GradPopulationContract.G) is solver.lattice
    populations = initial_fields(run_cfg, solver).dists
    assert populations["ft"].shape[1] == 16
    assert populations["gt"].shape[1] == 16


def test_a_dual_lattice_physics_gives_g_its_own_stencil() -> None:
    overrides = ("case.discretization.spatial.grid=[32]", *DUAL_LATTICE)
    run_cfg = compose_case("sod/default", overrides)
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)

    assert not solver.kinetics.lattice_map.is_single
    assert solver.kinetics.lattice_for(GradPopulationContract.F).Q == 16
    assert solver.kinetics.lattice_for(GradPopulationContract.G).Q == 9
    fields = initial_fields(run_cfg, solver)
    assert fields.dists["ft"].shape[1] == 16
    assert fields.dists["gt"].shape[1] == 9
    solver.kinetics.conserved_from_pops(fields)
    assert torch.isfinite(fields.observables["density"]).all()
    assert torch.isfinite(fields.observables["temperature"]).all()
    assert float(fields.observables["density"].min()) > 0.0


@pytest.mark.parametrize(
    ("dtype", "eps"),
    [(torch.float64, 2.220446049250313e-16), (torch.float32, 1.1920928955078125e-07)],
    ids=("float64", "float32"),
)
def test_the_abort_controls_default_to_the_precision_of_the_run(
    dtype: torch.dtype, eps: float
) -> None:
    controls = AbortControls.for_dtype(
        dtype, FiniteVolumeSolverConfig.model_validate({"cfl": 0.2})
    )

    assert controls.cfl_min == eps
    assert controls.min_dt is None
    assert controls.stall_cfl_ratio == pytest.approx(1.0e-3)
    assert controls.stall_steps == 1000


def test_the_abort_controls_take_the_case_overrides() -> None:
    finite_volume = FiniteVolumeSolverConfig.model_validate(
        {
            "cfl": 0.2,
            "cfl_min": 2.0e-6,
            "min_dt": 3.0e-13,
            "stall_cfl_ratio": 1.0e-2,
            "stall_steps": 200,
        }
    )

    controls = AbortControls.for_dtype(torch.float64, finite_volume)

    assert controls.cfl_min == pytest.approx(2.0e-6)
    assert controls.min_dt == pytest.approx(3.0e-13)
    assert controls.stall_cfl_ratio == pytest.approx(1.0e-2)
    assert controls.stall_steps == 200


def test_a_finite_volume_block_has_no_limit_on_refusals_in_a_row() -> None:
    """The CFL floor implies it: each refusal halves the CFL number."""
    with pytest.raises(ValidationError, match="max_consecutive_failures"):
        FiniteVolumeSolverConfig.model_validate(
            {"cfl": 0.2, "max_consecutive_failures": 12}
        )


def test_an_solver_steps_with_the_abort_controls_its_case_states() -> None:
    """
    They are stamped once, at construction, from the config the solver is given:

    not defaults first and the case's overrides after the factory returns.
    """
    run_cfg = compose_case(
        "sod/default",
        [
            "case.solver.cfl_min=2e-6",
            "case.solver.min_dt=3e-13",
            "case.solver.stall_steps=200",
        ],
    )

    solver = finite_volume_solver(build_finite_volume(run_cfg))

    assert solver.step_policy.cfl_min == pytest.approx(2.0e-6)
    assert solver.step_policy.min_dt == pytest.approx(3.0e-13)
    assert solver.step_policy.stall_steps == 200


def test_an_solver_that_states_no_floors_steps_to_the_precision_of_its_run() -> None:
    solver = finite_volume_solver(build_finite_volume(compose_case("sod/default")))

    assert solver.step_policy.cfl_min == solver.numeric.eps
    assert solver.step_policy.min_dt is None


def test_a_finite_volume_solver_has_its_forcing_when_it_is_built() -> None:
    """Attached while the solver is built, so it is whole when the factory returns."""
    solver = build_finite_volume(compose_case("testing/finite_volume_raw_sod"))
    solver = finite_volume_solver(solver)

    assert solver.force_applicator is not None


@pytest.mark.parametrize(
    ("case", "overrides", "counts"),
    [
        ("sod/default", ("case.discretization.spatial.grid=[32]",), (32,)),
        (
            "testing/finite_volume_2d_uniform",
            (
                "case.discretization.spatial.grid=[8,6]",
                "case.discretization.spatial.length=[0.5,0.375]",
            ),
            (8, 6),
        ),
    ],
    ids=("1d", "2d"),
)
def test_a_built_solver_reads_the_context_s_grid_and_keeps_no_mesh_of_its_own(
    case: str, overrides: tuple[str, ...], counts: tuple[int, ...]
) -> None:
    solver = finite_volume_solver(solver_for(case, *overrides))
    grid = solver.context.grid

    assert grid.counts == counts
    for attribute in ("grid", "nx", "dx"):
        assert not hasattr(solver, attribute)
    for axis, count in enumerate(counts):
        centers = grid.cell_centers(
            axis, device=solver.numeric.device, dtype=solver.numeric.dtype
        )
        assert centers.shape == (count,)


def test_finite_volume_2d_fields_are_physical_order() -> None:
    solver = solver_for(
        "testing/finite_volume_2d_uniform",
        "case.discretization.spatial.grid=[8,6]",
        "case.discretization.spatial.length=[0.5,0.375]",
    )
    fields = uniform_fields(solver)

    assert finite_volume_solver(solver).context.grid.counts == (8, 6)
    assert tuple(fields.observables["density"].shape[2:]) == (8, 6)
    assert tuple(fields.observables["velocity"].shape[1:]) == (2, 8, 6)
