# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/initialization/{loader,primitives}.py`: loading a case's initialize module,
dispatching its registered initializer, staging the domain boundary onto the solver, and
the pure reshaping of mesh primitives into fields."""

from __future__ import annotations

import types
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from neurde.config.common.boundary_conditions import (
    BoundaryConditions,
    FiniteVolumeBoundaryConditionError,
    GhostSpec,
    OutflowFace,
    ReflectiveFace,
)
from neurde.config.physics.compressible_fluids import CompressibleFluidsParameters
from neurde.config.project import case_group, group_module_path
from neurde.fields import Fields
from neurde.initialization.context import InitializeResult
from neurde.initialization.hooks import load_parameters_calculator
from neurde.initialization.loader import (
    case_initial_conditions,
    load_initialize,
    run_initialize,
    stage_boundary,
)
from neurde.initialization.primitives import (
    field_axes,
    paint_observables,
)
from neurde.simulation.access import kinetic_solver_of
from neurde.utils.importlib import load_python_module
from tests.support.assertions import present
from tests.support.cases import compose_case, parameters_of
from tests.support.contexts import complete_physics_parameters, initialize_context
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import build_finite_volume, fresh_solver_for, solver_for

_OPEN_OUTFLOW_BC = BoundaryConditions.model_validate(
    {"x": {"low": {"type": "neuman"}, "high": {"type": "neuman"}}}
)
_OUTFLOW = OutflowFace(type="outflow")


def _empty_fields() -> Fields:
    return Fields.build(catalog=None, dists={})


# ----------------------------------- loading hooks ----------------------------------- #

_DEMO_MODULE = (
    "from neurde.config.components.initial_conditions import InitialConditions\n"
    "from neurde.fields import Fields\n"
    "from neurde.initialization.hooks import initializer\n"
    "class DemoIC(InitialConditions):\n"
    "    k: int = 1\n"
    "    seed: int\n"
    "@initializer('demo', initial_conditions=DemoIC)\n"
    "def init_demo(solver, ctx, ic):\n"
    "    return Fields.build(catalog=None, dists={'F': ic.k}, "
    "observables={'rho': ic.seed})\n"
)


def _load_demo(tmp_path: Path, source: str = _DEMO_MODULE) -> types.ModuleType:
    init_path = tmp_path / "initialize.py"
    init_path.write_text(source)
    return load_python_module(init_path, module_name_prefix="demo", cache=False)


def _run_demo(
    module: types.ModuleType, *, case_id: str = "demo", **authored: object
) -> InitializeResult:
    solver = kinetic_solver_of(fresh_solver_for("testing/minimal"))
    ctx = replace(
        initialize_context("testing/minimal"),
        case_id=case_id,
        authored_initial_conditions=authored,
    )
    return load_initialize(module)(solver, ctx)


def test_the_hook_registered_for_the_case_paints_the_fields(
    tmp_path: Path,
) -> None:
    module = _load_demo(tmp_path)
    solver = kinetic_solver_of(fresh_solver_for("testing/minimal"))
    ctx = replace(
        initialize_context("testing/minimal"),
        case_id="demo",
        authored_initial_conditions={"seed": 7},
    )

    out = load_initialize(module)(solver, ctx)

    assert dict(out.fields.dists) == {"F": 1}, "the default lives on the model's field"
    assert dict(out.fields.observables) == {"rho": 7}
    assert out.population_corrector is None


def test_a_case_the_module_registers_nothing_for_is_an_error_listing_what_it_does(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match=r"no initializer for case 'typo'.*demo"):
        _run_demo(_load_demo(tmp_path), case_id="typo", seed=1)


def test_an_initial_condition_the_hook_does_not_declare_is_refused(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match=r"(?s)case 'demo'.*sede"):
        _run_demo(_load_demo(tmp_path), seed=1, sede=2)


def test_an_initial_condition_the_hook_requires_is_refused_when_missing(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match=r"(?s)case 'demo'.*seed"):
        _run_demo(_load_demo(tmp_path), k=2)


_NO_BLOCK_MODULE = (
    "from neurde.fields import Fields\n"
    "from neurde.initialization.hooks import initializer\n"
    "@initializer('demo')\n"
    "def init_demo(solver, ctx):\n"
    "    return Fields.build(catalog=None, dists={})\n"
)


def test_a_key_for_an_initializer_that_declares_none_names_it_and_says_it_takes_none(
    tmp_path: Path,
) -> None:
    module = _load_demo(tmp_path, _NO_BLOCK_MODULE)

    with pytest.raises(
        ValueError, match=r"(?s)case 'demo'.*'init_demo' declares no initial_conditions"
    ) as refusal:
        _run_demo(module, sede=2)

    assert "takes no keys of its own" in str(refusal.value)
    assert "['sede']" in str(refusal.value)
    _run_demo(module, density=1.0)


def test_two_initializers_for_one_case_are_an_error(tmp_path: Path) -> None:
    source = (
        "from neurde.fields import Fields\n"
        "from neurde.initialization.hooks import initializer\n"
        "@initializer('demo')\n"
        "def first(solver, ctx):\n"
        "    return Fields.empty()\n"
        "@initializer('demo')\n"
        "def second(solver, ctx):\n"
        "    return Fields.empty()\n"
    )
    with pytest.raises(ValueError, match="two initializers"):
        _run_demo(_load_demo(tmp_path, source))


def test_a_registered_population_corrector_is_handed_the_validated_block(
    tmp_path: Path,
) -> None:
    source = _DEMO_MODULE + (
        "@init_demo.population_corrector\n"
        "def fneq_demo(solver, observables, ic):\n"
        "    return {'F': (observables, ic.k)}\n"
    )
    out = _run_demo(_load_demo(tmp_path, source), k=3, seed=1)

    assert out.population_corrector is not None
    solver = kinetic_solver_of(fresh_solver_for("testing/minimal"))
    observables = {"x": torch.ones(1)}
    assert out.population_corrector(solver, observables) == {"F": (observables, 3)}


def test_one_initializer_serves_every_case_it_is_registered_for(
    tmp_path: Path,
) -> None:
    source = _DEMO_MODULE.replace(
        "@initializer('demo',", "@initializer('demo', 'twin',"
    )
    assert dict(
        _run_demo(
            _load_demo(tmp_path, source), case_id="twin", seed=4
        ).fields.observables
    ) == {"rho": 4}


def test_the_initialize_module_of_a_case_is_its_groups() -> None:
    init_path = group_module_path(
        case_group("flow_around_objects/cylinder"), "initialize"
    )
    assert init_path is not None
    assert init_path.name == "initialize.py"


def test_a_case_hook_closes_the_parameters_of_its_own_case() -> None:
    """``parameters_calculator_control_steady_stop`` rests the far field."""
    run_cfg = compose_case("testing/control_steady_stop")
    assert (
        present(parameters_of(run_cfg, CompressibleFluidsParameters).reference).velocity
        is None
    )
    assert (
        present(
            complete_physics_parameters(
                run_cfg, kind=CompressibleFluidsParameters
            ).reference
        ).velocity
        == 0.0
    )


def test_a_case_hook_is_not_required_of_its_sibling_cases() -> None:
    """
    Regression: adding ``parameters_calculator_control_steady_stop`` to the testing
    group broke every other case in it.
    """
    run_cfg = compose_case("testing/minimal_compressible")
    assert (
        present(
            complete_physics_parameters(
                run_cfg, kind=CompressibleFluidsParameters
            ).reference
        ).velocity
        is None
    )


def test_a_group_without_a_parameters_hook_has_no_parameters_calculator() -> None:
    assert load_parameters_calculator("doubly_periodic/shear_layer") is None


def test_a_case_with_no_group_has_no_initializer_to_run() -> None:
    run_cfg = compose_case("sod/default")
    ungrouped = run_cfg.model_copy(
        update={"simulation": run_cfg.simulation.model_copy(update={"group": None})}
    )

    with pytest.raises(ValueError, match="has no group"):
        run_initialize(kinetic_solver_of(solver_for("sod/default")), ungrouped, None)


def test_a_case_with_no_group_declares_no_initial_conditions_model() -> None:
    run_cfg = compose_case("sod/default")
    ungrouped = run_cfg.model_copy(
        update={"simulation": run_cfg.simulation.model_copy(update={"group": None})}
    )

    with pytest.raises(ValueError, match="has no group"):
        case_initial_conditions(ungrouped, None)


# ------------------------------- mesh primitives to fields ------------------------------- #


def test_field_axes_1d_pads_transverse_velocity() -> None:
    ux = torch.tensor([0.1, 0.2, 0.3])
    axes = field_axes(
        {
            "density": torch.tensor([1.0, 2.0, 3.0]),
            "velocity": ux,
            "temperature": torch.tensor([0.5, 0.6, 0.7]),
        },
        spatial_ndim=1,
        velocity_components=2,
    )
    assert axes["density"].shape == (1, 1, 3)
    assert axes["temperature"].shape == (1, 1, 3)
    assert axes["velocity"].shape == (1, 2, 3)
    assert torch.allclose(axes["velocity"][0, 0], ux)
    assert torch.allclose(axes["velocity"][0, 1], torch.zeros(3))


def test_field_axes_2d_last_dim_velocity_and_a_batch() -> None:
    u = torch.stack([torch.full((2, 3), 1.5), torch.full((2, 3), -0.5)], dim=-1)
    axes = field_axes(
        {"density": torch.ones(2, 3), "velocity": u},
        spatial_ndim=2,
        velocity_components=2,
        batch=4,
    )
    assert axes["density"].shape == (4, 1, 2, 3)
    assert axes["velocity"].shape == (4, 2, 2, 3)
    assert torch.allclose(axes["velocity"][3, 0], torch.full((2, 3), 1.5))
    assert torch.allclose(axes["velocity"][3, 1], torch.full((2, 3), -0.5))


def test_field_axes_keeps_the_channels_of_a_field_that_is_not_velocity() -> None:
    field = torch.ones(5, 3)
    axes = field_axes({"magnetic_field": field}, spatial_ndim=1, velocity_components=2)

    assert axes["magnetic_field"].shape == (1, 3, 5)


def test_field_axes_rejects_wrong_rank() -> None:
    with pytest.raises(ValueError, match="density must be rank 2"):
        field_axes({"density": torch.ones(4)}, spatial_ndim=2, velocity_components=2)


def test_field_axes_rejects_fields_of_different_shapes() -> None:
    with pytest.raises(ValueError, match="spatial shape"):
        field_axes(
            {"density": torch.ones(4), "temperature": torch.ones(5)},
            spatial_ndim=1,
            velocity_components=1,
        )


def test_field_axes_rejects_more_velocity_components_than_the_lattice_has() -> None:
    with pytest.raises(ValueError, match="3 components"):
        field_axes(
            {"velocity": torch.zeros(4, 3)}, spatial_ndim=1, velocity_components=2
        )


def test_paint_observables_1d_gas_given_a_pressure_leaves_the_boundary_to_the_caller() -> (
    None
):
    solver = finite_volume_solver(fresh_solver_for("testing/finite_volume_raw_sod"))
    x = solver.context.grid.cell_centers(
        0, device=solver.numeric.device, dtype=solver.numeric.dtype
    )
    pressure = 0.5

    def observables(cell_x: torch.Tensor) -> dict[str, torch.Tensor]:
        assert torch.equal(cell_x, x)
        return {
            "density": torch.ones_like(x),
            "velocity": torch.zeros_like(x),
            "pressure": torch.full_like(x, pressure),
        }

    ctx = replace(
        initialize_context("testing/finite_volume_raw_sod"),
        boundary_conditions=_OPEN_OUTFLOW_BC,
    )
    fields = paint_observables(solver, ctx, observables)

    n_cells = int(x.numel())
    assert not fields.dists, "the rollout seeds the populations, as it does for the LBM"
    assert fields.observables["density"].shape == (1, 1, n_cells)
    assert fields.observables["velocity"].shape == (
        1,
        int(solver.lattice.D),
        n_cells,
    )
    assert fields.observables["temperature"].shape == (1, 1, n_cells)
    r_specific = float(solver.physics.physics_parameters.R_specific)
    torch.testing.assert_close(
        fields.observables["temperature"],
        torch.full((1, 1, n_cells), pressure / r_specific, dtype=x.dtype),
    )


def test_paint_observables_refuses_a_density_of_the_wrong_shape_beside_a_pressure() -> (
    None
):
    """The refusal names the field, before the pressure is divided by the density."""
    solver = finite_volume_solver(fresh_solver_for("testing/finite_volume_raw_sod"))
    x = solver.context.grid.cell_centers(
        0, device=solver.numeric.device, dtype=solver.numeric.dtype
    )

    def observables(cell_x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "density": torch.ones(cell_x.numel() + 1, dtype=cell_x.dtype),
            "velocity": torch.zeros_like(x),
            "pressure": torch.full_like(x, 0.5),
        }

    with pytest.raises(ValueError, match="spatial shape"):
        paint_observables(
            solver, initialize_context("testing/finite_volume_raw_sod"), observables
        )


def test_paint_observables_3d_periodic() -> None:
    solver = finite_volume_solver(fresh_solver_for("testing/finite_volume_3d_uniform"))
    options: dict[str, Any] = {
        "device": solver.numeric.device,
        "dtype": solver.numeric.dtype,
    }
    centers = [solver.context.grid.cell_centers(axis, **options) for axis in range(3)]
    shape = tuple(int(c.numel()) for c in centers)

    def observables(*cells: torch.Tensor) -> dict[str, torch.Tensor]:
        for axis, cell in enumerate(cells):
            assert torch.equal(cell, centers[axis])
        return {
            "density": torch.ones(shape, **options),
            "velocity": torch.zeros((*shape, 3), **options),
            "pressure": torch.full(shape, 0.5, **options),
        }

    ctx = initialize_context("testing/finite_volume_3d_uniform")
    fields = paint_observables(solver, ctx, observables)

    assert fields.observables["density"].shape == (1, 1, *shape)
    assert fields.observables["velocity"].shape == (1, 3, *shape)


# --------------------------------- staging the boundary --------------------------------- #


@pytest.mark.parametrize(
    ("case", "boundary", "faces"),
    [
        pytest.param(
            "testing/finite_volume_2d_uniform",
            BoundaryConditions.model_validate(
                {
                    "x": {"low": {"type": "neuman"}, "high": {"type": "reflective"}},
                    "y": {"low": {"type": "neuman"}, "high": {"type": "neuman"}},
                }
            ),
            {
                "x": (_OUTFLOW, ReflectiveFace(type="reflective")),
                "y": (_OUTFLOW, _OUTFLOW),
            },
            id="2d_open_and_reflective",
        ),
        pytest.param(
            "testing/finite_volume_raw_sod",
            _OPEN_OUTFLOW_BC,
            {"x": (_OUTFLOW, _OUTFLOW)},
            id="1d_open_ends",
        ),
    ],
)
def test_staging_the_boundary_resolves_each_face_onto_the_solver(
    case: str,
    boundary: BoundaryConditions,
    faces: dict[str, tuple[GhostSpec, GhostSpec]],
) -> None:
    """The case's domain boundary lands on the solver as per-face rules: ``neuman`` is
    an outflow, and the face map answers by axis and side."""
    solver = finite_volume_solver(build_finite_volume(compose_case(case)))
    ctx = replace(initialize_context(case), boundary_conditions=boundary)

    stage_boundary(_empty_fields(), ctx, solver=solver)

    assert solver.boundary.faces == faces
    assert solver.boundary.face(0, "low") == _OUTFLOW


@pytest.mark.parametrize(
    "boundary",
    [
        pytest.param(
            BoundaryConditions.model_validate(
                {
                    "x": {
                        "low": {
                            "type": "neuman",
                            "absorbing": {"width": 8, "sigma_max": 0.3},
                        }
                    }
                }
            ),
            id="absorbing_layer",
        ),
        pytest.param(_OPEN_OUTFLOW_BC, id="mappable_open_ends"),
    ],
)
def test_an_lbm_run_stages_no_faces_and_accepts_what_only_it_can_hold(
    boundary: BoundaryConditions,
) -> None:
    solver = kinetic_solver_of(fresh_solver_for("testing/minimal"))
    ctx = replace(initialize_context("testing/minimal"), boundary_conditions=boundary)

    stage_boundary(_empty_fields(), ctx, solver=solver)

    assert not hasattr(solver, "boundary")


def test_staging_refuses_an_empty_boundary_for_a_finite_volume_run() -> None:
    solver = finite_volume_solver(
        build_finite_volume(compose_case("testing/finite_volume_raw_sod"))
    )
    ctx = replace(
        initialize_context("testing/finite_volume_raw_sod"),
        boundary_conditions=BoundaryConditions(),
    )
    with pytest.raises(ValueError, match="non-empty mapping"):
        stage_boundary(_empty_fields(), ctx, solver=solver)


def test_staging_a_finite_volume_run_propagates_the_face_resolver_errors() -> None:
    """A face only the LBM solver implements is refused for a finite-volume run, by name."""
    solver = finite_volume_solver(
        build_finite_volume(compose_case("testing/finite_volume_raw_sod"))
    )
    ctx = replace(
        initialize_context("testing/finite_volume_raw_sod"),
        boundary_conditions=BoundaryConditions.model_validate(
            {
                "x": {
                    "low": {"type": "characteristic_outflow"},
                    "high": {"type": "neuman"},
                }
            }
        ),
    )
    with pytest.raises(FiniteVolumeBoundaryConditionError, match="LBM face BC"):
        stage_boundary(_empty_fields(), ctx, solver=solver)
