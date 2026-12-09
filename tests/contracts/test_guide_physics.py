# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The page ``docs/api/physics.qmd`` says what its cells and its plugins do.

The cells run as in ``test_tutorial_cells``. The plugin recipes of the page are static
blocks, so the test takes each block out of the page text and runs it, with the clean-up
that a plugin test needs: a plugin left in the registries would stay for the rest of the
session.
"""

from __future__ import annotations

import ast
import json
import logging
import math
import re
import subprocess
import sys
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from typing import Any, cast, get_args

import neurde
import pytest
import torch
from neurde.api.config import OptimalDerivationConfig
from neurde.api.core import (
    Fields,
    FlowReference,
    ObstacleSpeeds,
    OptimalScalesResult,
    UnitSystem,
)
from neurde.api.physics import (
    GRID_OPTIMIZER_REGISTRY,
    MHD,
    PHYSICS_CONFIGS,
    PHYSICS_FAMILIES,
    PHYSICS_REGISTRY,
    BaseGridOptimizer,
    CompressibleFluids,
    IsothermalPhysics,
    IsothermalPhysicsParameters,
    SolverFamily,
    ViscousPhysics,
    ViscousPhysicsParameters,
    WeaklyCompressibleFluidsPhysicsParameters,
    WeaklyCompressibleIsothermalFluids,
    WeaklyCompressibleReferenceState,
    get_grid_optimizer,
    get_physics_class,
    register_grid_optimizer,
)
from neurde.api.runtime import NeurdeProcessLog, single_process_config
from neurde.api.solvers import LBMSolver
from neurde.physics_schemes.registry import physics_solver_families
from neurde.public import PUBLIC_API
from pydantic import ValidationError
from tests.contracts.suite_scan import REPO_ROOT
from tests.contracts.test_tutorial_cells import API_GUIDES, CELL, run_cells
from tests.support.assertions import narrow, present

PAGE = API_GUIDES / "physics.qmd"
TAG = "hot_gas"
GAS_BLOCK = re.compile(
    r"^```python\n(# plugin: hot_gas\n.*?)^```", re.DOTALL | re.MULTILINE
)
GRID_BLOCK = re.compile(
    r"^```python\n(# plugin: grid_optimizer\n.*?)^```", re.DOTALL | re.MULTILINE
)
ANY_BLOCK = re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE)
Build = Callable[..., tuple[Any, Any]]


def block_source(pattern: re.Pattern[str]) -> str:
    """The code of the one plugin block of the page that *pattern* finds."""
    found = pattern.findall(PAGE.read_text())
    assert len(found) == 1, "the page holds exactly one such plugin block"
    return found[0]


def run_block(source: str, name: str) -> dict[str, object]:
    """Run a block as a reader copies it, and return its namespace."""
    namespace: dict[str, object] = {"__name__": f"plugin_{name}"}
    exec(compile(source, f"api-physics {name}", "exec", dont_inherit=True), namespace)  # noqa: S102
    return namespace


def take_away() -> None:
    """Remove what the blocks register, from every registry that they fill."""
    PHYSICS_CONFIGS.models.pop(TAG, None)
    PHYSICS_REGISTRY.pop(TAG, None)
    PHYSICS_FAMILIES.pop((TAG, "lbm"), None)
    PHYSICS_FAMILIES.pop((TAG, "finite_volume"), None)
    GRID_OPTIMIZER_REGISTRY.pop(TAG, None)


@contextmanager
def registered(*patterns: re.Pattern[str]) -> Generator[dict[str, object]]:
    """Run the blocks that *patterns* find, and take away what they registered after."""
    namespace: dict[str, object] = {}
    try:
        for pattern in patterns:
            namespace.update(run_block(block_source(pattern), TAG))
        yield namespace
    finally:
        take_away()


@pytest.fixture(scope="module")
def page() -> dict[str, object]:
    """The namespace that the cells of the page leave."""
    return run_cells(PAGE.read_text(), PAGE.stem)


@pytest.fixture
def hot_gas() -> Iterator[dict[str, object]]:
    """The physics block of the page, registered for one test."""
    with registered(GAS_BLOCK) as namespace:
        yield namespace


@pytest.fixture
def hot_gas_grid() -> Iterator[dict[str, object]]:
    """Both blocks of the page, registered for one test."""
    with registered(GAS_BLOCK, GRID_BLOCK) as namespace:
        yield namespace


def heated_gas(pressure: float) -> Callable[[torch.Tensor], dict[str, torch.Tensor]]:
    """A gas at rest with unit density and the stated pressure."""

    def paint(x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "density": torch.ones_like(x),
            "velocity": torch.zeros_like(x),
            "pressure": torch.full_like(x, pressure),
        }

    return paint


def hot_gas_run(page: dict[str, object], namespace: dict[str, object]) -> Any:
    """The run of the page's gas, with the physics of the plugin."""
    parameters = cast(Any, page["CompressibleFluidsParameters"])(
        dimension=1, specific_heat_ratio=1.4, dynamic_viscosity=1e-5
    )
    config = cast(Callable[..., object], namespace["HotGasConfig"])(
        parameters=parameters
    )
    run_cfg, _ = cast(Build, page["build"])(
        config,
        "D2Q16",
        [16],
        [1.0],
        cast(Any, page["BoundaryConditions"])(
            x=cast(Any, page["AxisFaces"])(
                low=cast(Any, page["NeumanFace"])(),
                high=cast(Any, page["NeumanFace"])(),
            )
        ),
    )
    return run_cfg


def step_hot_gas(
    page: dict[str, object], run_cfg: Any, pressure: float, logger: NeurdeProcessLog
) -> tuple[Any, Fields]:
    """Build the run of the plugin with *logger*, and step it from *pressure*."""
    solver = neurde.build_solver(
        run_cfg, logger=logger, process_config=single_process_config(device="cpu")
    )
    initial_state = cast(Callable[..., Fields], page["initial_state"])
    with torch.no_grad():
        stepped = solver(
            initial_state(solver, run_cfg, heated_gas(pressure)),
            pred_length=3,
            save_results=False,
        )
    return solver, stepped


# ---- the cells of the page ----


def test_the_catalog_lists_six_block_tags_and_six_classes(
    page: dict[str, object],
) -> None:
    classes = cast(dict[str, Any], page["classes"])
    models = PHYSICS_CONFIGS.models

    assert len(classes) == 6
    assert classes["mhd"] is MHD
    assert sorted(models) == sorted(classes)
    assert [
        tag for tag in classes if "finite_volume" not in physics_solver_families(tag)
    ] == [
        "acoustic",
        "mhd",
    ]
    for tag, cls in classes.items():
        assert get_physics_class(tag) is cls
    assert get_args(SolverFamily) == ("lbm", "finite_volume")


def test_each_class_states_its_pressure_convention(page: dict[str, object]) -> None:
    classes = cast(dict[str, Any], page["classes"])
    conventions = {tag: cls.pressure_convention.value for tag, cls in classes.items()}

    assert conventions == {
        "acoustic": "fluctuation_referenced",
        "compressible_fluids": "absolute",
        "compressible_mhd": "absolute",
        "mhd": "none",
        "shallow_water": "none",
        "weakly_compressible_isothermal_fluids": "fluctuation_referenced",
    }
    assert classes["shallow_water"].core_observables(2)[0] == "height"
    assert "pressure" not in classes["mhd"].core_observables(2)


def test_a_new_physics_implements_two_methods(page: dict[str, object]) -> None:
    base = cast(Any, page["BasePhysics"])

    assert sorted(base.__abstractmethods__) == [
        "get_observables",
        "viscous_time",
    ]
    assert sorted(ViscousPhysics.__abstractmethods__) == ["get_observables"]
    assert sorted(BaseGridOptimizer.__abstractmethods__) == [
        "missing_inputs",
        "optimize",
    ]


def test_each_class_names_its_runtime_parameters(
    page: dict[str, object],
) -> None:
    classes = cast(dict[str, Any], page["classes"])
    names = {tag: cls.PhysicsParameters.__name__ for tag, cls in classes.items()}

    assert names == {
        "acoustic": "AcousticPhysicsParameters",
        "compressible_fluids": "CompressibleFluidsPhysicsParameters",
        "compressible_mhd": "CompressibleMhdPhysicsParameters",
        "mhd": "MhdPhysicsParameters",
        "shallow_water": "ShallowWaterPhysicsParameters",
        "weakly_compressible_isothermal_fluids": (
            "WeaklyCompressibleFluidsPhysicsParameters"
        ),
    }
    assert issubclass(MHD, IsothermalPhysics)
    assert issubclass(MHD.PhysicsParameters, IsothermalPhysicsParameters)
    assert issubclass(classes["acoustic"], ViscousPhysics)
    assert not issubclass(classes["compressible_fluids"], ViscousPhysics)


def test_the_parameters_own_the_defaults_that_the_page_names(
    page: dict[str, object],
) -> None:
    gas = cast(Any, page["gas_block"])
    water = cast(Any, page["water_block"])

    assert gas.prandtl == 0.71
    assert gas.reference.density == 1.0
    assert gas.reference.temperature is None
    assert water.kinematic_viscosity == 0.01
    assert water.pressure_split == "lattice"
    assert water.coriolis is None


def test_the_refusals_of_the_page_are_the_ones_it_prints(
    page: dict[str, object],
) -> None:
    refusals = cast(dict[str, Callable[[], object]], page["refusals"])
    messages: dict[str, str] = {}
    for name, build in refusals.items():
        with pytest.raises(ValidationError) as caught:
            build()
        messages[name] = caught.value.errors()[0]["msg"]

    assert messages["negative Reynolds"] == "Input should be greater than 0"
    assert (
        "which also needs gas_temperature"
        in messages["fluid without a gas temperature"]
    )
    assert (
        "exactly one of prandtl_m and magnetic_resistivity"
        in messages["no resistivity"]
    )
    assert "kinematic_viscosity is required" in messages["no viscosity"]
    assert (
        "2 layers need 1 interface between them, got 0"
        in (messages["layers without an interface"])
    )
    assert "exactly one of relaxation_excess" in messages["two dissipations"]
    assert "not both" in messages["two shallow-water viscosities"]


def test_the_closure_gives_the_speed_and_the_viscosity_of_the_page(
    page: dict[str, object],
) -> None:
    closed = cast(Any, page["closed"])
    authored = cast(Any, page["authored"])
    radius = cast(float, page["radius"])
    speed = 0.3 * math.sqrt(1.4)

    assert radius == pytest.approx(4.0 * 0.05)
    assert closed.reference.length == pytest.approx(2 * radius)
    assert closed.reference.velocity == pytest.approx(speed)
    assert closed.kinematic_viscosity == pytest.approx(speed * 2 * radius / 200.0)
    assert closed.dynamic_viscosity == pytest.approx(closed.kinematic_viscosity)
    assert closed.reynolds == 200.0
    assert authored.reference.length is None
    assert authored.kinematic_viscosity is None


def test_the_runtime_parameters_are_the_lattice_ones_of_an_isothermal_fluid(
    page: dict[str, object],
) -> None:
    runtime = cast(Any, page["runtime"])

    assert type(runtime) is WeaklyCompressibleFluidsPhysicsParameters
    assert isinstance(runtime, ViscousPhysicsParameters)
    assert isinstance(runtime, IsothermalPhysicsParameters)
    assert type(runtime.reference) is WeaklyCompressibleReferenceState
    assert float(runtime.fluid_sound_speed) == pytest.approx(math.sqrt(1 / 3))
    assert float(runtime.velocity_init) == pytest.approx(0.1 * math.sqrt(1 / 3))
    assert runtime.reference.scales() == {"density": 1.0}
    assert type(runtime).lattice_variance is True


def test_the_porous_medium_fills_its_brick_and_publishes_one_copy_per_member(
    page: dict[str, object],
) -> None:
    medium = cast(Any, page["medium"])
    published = cast(dict[str, torch.Tensor], page["published"])

    assert tuple(medium.porosity.shape) == (1, 1, 4, 3)
    assert bool((medium.porosity == 0.8).all())
    assert tuple(published["porosity"].shape) == (2, 1, 4, 3)
    assert bool((published["porosity"] == 0.8).all())


def test_a_run_holds_the_physics_that_the_page_names(page: dict[str, object]) -> None:
    assert type(page["gas"]).__name__ == "FiniteVolumeCompressibleFluids"
    assert isinstance(page["fluid"], WeaklyCompressibleIsothermalFluids)
    assert isinstance(page["gas"], CompressibleFluids)
    assert cast(Any, page["gas"]).realizability() is not None
    assert cast(Any, page["fluid"]).realizability() is None
    assert isinstance(page["fluid"], IsothermalPhysics)
    assert isinstance(page["fluid"], ViscousPhysics)
    assert not isinstance(page["gas"], ViscousPhysics)


def test_each_convention_inverts_the_pressure_that_it_records(
    page: dict[str, object],
) -> None:
    gas_pressure = cast(torch.Tensor, page["gas_pressure"])
    fluid_pressure = cast(torch.Tensor, page["fluid_pressure"])
    mass = cast(torch.Tensor, page["mass"])
    gas = cast(Any, page["gas"])
    fluid = cast(Any, page["fluid"])
    theta = cast(float, page["theta"])

    assert gas_pressure.flatten().tolist() == pytest.approx([1.0, 1.545])
    assert fluid_pressure.flatten().tolist() == pytest.approx([0.0, 0.03 / 3])
    heat = cast(torch.Tensor, page["heat"])
    assert gas.get_density(gas_pressure, heat).flatten().tolist() == pytest.approx(
        mass.flatten().tolist()
    )
    inverted = fluid.get_density(
        fluid_pressure, torch.tensor(theta, dtype=torch.float64)
    )
    assert inverted.flatten().tolist() == pytest.approx(mass.flatten().tolist())
    assert theta == pytest.approx(1 / 3)


def test_the_readers_of_a_pinned_temperature_refuse_a_gas(
    page: dict[str, object],
) -> None:
    lattice_variance = cast(Callable[[object], float], page["lattice_variance"])
    constant_temperature = cast(Callable[..., object], page["constant_temperature"])

    with pytest.raises(TypeError, match="not a lattice variance"):
        lattice_variance(page["gas"])
    with pytest.raises(TypeError, match="has no constant temperature"):
        constant_temperature(page["gas"], page["mass"])
    pinned = cast(torch.Tensor, constant_temperature(page["fluid"], page["mass"]))
    assert tuple(pinned.shape) == (1, 1, 1)


def test_the_gas_contract_admits_the_cell_with_energy_and_not_the_one_without(
    page: dict[str, object],
) -> None:
    realizability = cast(Any, page["realizability"])
    state = cast(dict[str, torch.Tensor], page["state"])

    assert realizability.admissible(state).flatten().tolist() == [True, False]
    assert float(realizability.speed(state, 0)[0, 0, 0]) == pytest.approx(
        math.sqrt(1.4)
    )
    flux = realizability.flux(state, 0)["momentum_density"].flatten().tolist()
    assert flux == pytest.approx([1.0, -0.4])


def test_the_shear_loses_energy_and_keeps_its_mass(page: dict[str, object]) -> None:
    stepped = narrow(page["stepped"], Fields)
    shear = cast(Callable[..., dict[str, torch.Tensor]], page["shear"])
    energy = cast(Callable[[Fields], float], page["energy"])
    x = torch.linspace(0.5, 15.5, 16, dtype=torch.float64)
    start = float(0.5 * (shear(x, x)["velocity"] ** 2).sum())

    assert int(stepped.observables["time_index"]) == 20
    assert 0.5 < energy(stepped) / start < 1.0
    mass = float(stepped.observables["density"].sum())
    assert mass == pytest.approx(16 * 16, rel=1e-6)


def test_two_sources_add_their_rates(page: dict[str, object]) -> None:
    total = cast(Any, page["total"])

    assert total.mass.flatten().tolist() == [1.0] * 4
    assert total.force.flatten().tolist() == [5.0] * 4
    assert total.implicit is False


def test_a_refused_registration_leaves_the_registry_as_it_was(
    page: dict[str, object],
) -> None:
    registrations = cast(dict[str, Callable[[], object]], page["registrations"])
    taken = PHYSICS_REGISTRY["acoustic"]
    errors: dict[str, Exception] = {}
    for name, register in registrations.items():
        with pytest.raises((TypeError, ValueError)) as caught:
            register()
        errors[name] = caught.value

    assert isinstance(errors["a dict"], TypeError)
    assert "Duplicate physics registration for 'acoustic'" in str(
        errors["a tag in use"]
    )
    assert "must state its pressure_convention" in str(errors["no pressure convention"])
    assert "at least one recorded observable" in str(errors["no recorded observable"])
    assert PHYSICS_REGISTRY["acoustic"] is taken
    assert "dict_gas" not in PHYSICS_REGISTRY
    assert "bare" not in PHYSICS_REGISTRY
    assert "mute" not in PHYSICS_REGISTRY


def test_the_lookups_return_what_the_registries_hold(page: dict[str, object]) -> None:
    classes = cast(dict[str, Any], page["classes"])
    optimizers = {"acoustic", "compressible_fluids", "mhd", "shallow_water"}
    optimizers.add("weakly_compressible_isothermal_fluids")

    assert {tag: PHYSICS_REGISTRY[tag] for tag in classes} == classes
    assert get_physics_class("shallow_water") is classes["shallow_water"]
    optimizer = get_grid_optimizer("shallow_water")
    assert type(optimizer) is GRID_OPTIMIZER_REGISTRY["shallow_water"]
    assert optimizers <= set(GRID_OPTIMIZER_REGISTRY)
    assert "compressible_mhd" not in GRID_OPTIMIZER_REGISTRY
    with pytest.raises(KeyError, match="Unknown physics type 'plasma'") as unknown:
        get_physics_class("plasma")
    sentence = unknown.value.args[0]
    assert f"the registered ones are {sorted(PHYSICS_REGISTRY)}" in sentence
    assert "'neurde.plugins' entry-point group" in sentence
    assert "`plugins:` in configs/config.yaml" in sentence
    with pytest.raises(KeyError, match="has no grid optimizer") as none:
        get_grid_optimizer("compressible_mhd")
    assert str(sorted(optimizers)) in none.value.args[0]


LAZY_REGISTRIES = """
import json

from neurde.api.physics import (
    GRID_OPTIMIZER_REGISTRY,
    PHYSICS_REGISTRY,
    get_grid_optimizer,
)

before = [sorted(PHYSICS_REGISTRY), sorted(GRID_OPTIMIZER_REGISTRY)]
get_grid_optimizer("shallow_water")
print(json.dumps([*before, sorted(GRID_OPTIMIZER_REGISTRY)]))
"""


def test_the_grid_optimizers_load_at_the_first_lookup_and_the_physics_at_import() -> (
    None
):
    done = subprocess.run(
        [sys.executable, "-c", LAZY_REGISTRIES],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO_ROOT,
    )
    physics, before, after = json.loads(done.stdout.splitlines()[-1])

    assert len(physics) == 6
    assert before == []
    assert len(after) == 5
    assert "compressible_mhd" not in after


def test_only_a_solver_that_settles_scales_runs_the_startup_checks_of_a_physics(
    page: dict[str, object],
) -> None:
    finite_volume = cast(Any, page["gas_solver"])

    assert LBMSolver.settles_scales is True
    assert type(finite_volume).__name__ == "FiniteVolumeSolver"
    assert finite_volume.settles_scales is False


def test_the_block_registry_selects_a_model_by_tag_and_names_the_known_tags(
    page: dict[str, object],
) -> None:
    shallow_block = cast(dict[str, Any], page["shallow_block"])

    block = PHYSICS_CONFIGS.validate(shallow_block)
    assert type(block) is PHYSICS_CONFIGS.models["shallow_water"]
    with pytest.raises(ValueError, match="unknown physics type 'plasma'") as caught:
        PHYSICS_CONFIGS.validate({"type": "plasma"})
    assert str(sorted(PHYSICS_CONFIGS.models)) in str(caught.value)


# ---- the plugin blocks of the page ----


def test_the_physics_block_registers_one_tag_in_both_registries(
    hot_gas: dict[str, object],
) -> None:
    config = narrow(hot_gas["HotGasConfig"], type)

    assert PHYSICS_CONFIGS.models[TAG] is config
    assert PHYSICS_REGISTRY[TAG] is hot_gas["HotGas"]
    assert get_physics_class(TAG) is hot_gas["HotGas"]
    assert issubclass(PHYSICS_REGISTRY[TAG], CompressibleFluids)


def test_a_case_names_the_plugin_physics_as_it_names_the_gas(
    hot_gas: dict[str, object],
) -> None:
    block = PHYSICS_CONFIGS.validate(
        {
            "type": TAG,
            "parameters": {
                "dimension": 1,
                "specific_heat_ratio": 1.4,
                "dynamic_viscosity": 1e-5,
            },
        }
    )

    assert type(block) is hot_gas["HotGasConfig"]


def test_the_plugin_gas_passes_at_unit_temperature_and_warns_when_hot(
    page: dict[str, object], hot_gas: dict[str, object]
) -> None:
    run_cfg = hot_gas_run(page, hot_gas)
    cool_solver, cool = step_hot_gas(page, run_cfg, 1.0, NeurdeProcessLog.null("cool"))
    hot_solver, hot = step_hot_gas(page, run_cfg, 4.0, NeurdeProcessLog.null("hot"))

    assert type(hot_solver.physics).__name__ == "HotGasFiniteVolume"
    (cool_row,) = cool_solver.physics.rollout_checks(cool)
    (hot_row,) = hot_solver.physics.rollout_checks(hot)
    assert (cool_row.name, cool_row.status) == ("hot gas temperature", "PASS")
    assert (hot_row.name, hot_row.status) == ("hot gas temperature", "WARN")
    assert cool_row.value == pytest.approx(1.0)
    assert hot_row.value == pytest.approx(4.0)
    assert hot_row.threshold == "<= 2.0"


def test_the_host_reports_the_warning_of_the_plugin_once(
    page: dict[str, object],
    hot_gas: dict[str, object],
    caplog: pytest.LogCaptureFixture,
) -> None:
    run_cfg = hot_gas_run(page, hot_gas)

    with caplog.at_level(logging.WARNING, logger="neurde.tests.guide_physics"):
        step_hot_gas(page, run_cfg, 4.0, NeurdeProcessLog("neurde.tests.guide_physics"))
    rows = [
        record.getMessage()
        for record in caplog.records
        if "hot gas temperature" in record.getMessage()
    ]

    assert len(rows) == 1
    assert "WARN" in rows[0]
    assert "lower the pressure of the initial state" in rows[0]


def test_the_plugin_physics_leaves_no_trace_once_it_is_taken_away() -> None:
    with registered(GAS_BLOCK, GRID_BLOCK):
        assert TAG in PHYSICS_CONFIGS.models
        assert TAG in GRID_OPTIMIZER_REGISTRY

    assert TAG not in PHYSICS_CONFIGS.models
    assert TAG not in PHYSICS_REGISTRY
    assert TAG not in GRID_OPTIMIZER_REGISTRY
    with pytest.raises(KeyError, match="Unknown physics type 'hot_gas'"):
        get_physics_class(TAG)


def test_the_grid_optimizer_block_registers_under_the_tag_of_its_physics(
    hot_gas_grid: dict[str, object],
) -> None:
    optimizer_class = narrow(hot_gas_grid["HotGasGridOptimizer"], type)
    optimizer = get_grid_optimizer(TAG)

    assert GRID_OPTIMIZER_REGISTRY[TAG] is optimizer_class
    assert issubclass(optimizer_class, BaseGridOptimizer)
    assert optimizer_class.physics_type == TAG
    assert type(optimizer) is optimizer_class


def test_the_grid_optimizer_names_the_inputs_that_a_case_lacks(
    hot_gas_grid: dict[str, object],
) -> None:
    optimizer = get_grid_optimizer(TAG)
    reference = FlowReference()
    optimal = OptimalDerivationConfig()
    stated = {"specific_heat_ratio": 1.4, "mach": 0.1, "reynolds": 100.0}

    assert optimizer.missing_inputs(
        parameters={}, reference=reference, optimal_cfg=optimal, domain_length=None
    ) == ["specific_heat_ratio", "mach", "reynolds"]
    assert optimizer.missing_inputs(
        parameters={"mach": 0.1},
        reference=reference,
        optimal_cfg=optimal,
        domain_length=None,
    ) == ["specific_heat_ratio", "reynolds"]
    assert (
        optimizer.missing_inputs(
            parameters=stated,
            reference=reference,
            optimal_cfg=optimal,
            domain_length=None,
        )
        == []
    )


def test_a_second_optimizer_under_the_same_tag_is_refused(
    hot_gas_grid: dict[str, object],
) -> None:
    class Other(BaseGridOptimizer):
        def missing_inputs(self, **_: Any) -> list[str]:
            return []

        def optimize(self, **_: Any) -> Any:
            raise NotImplementedError

    with pytest.raises(ValueError, match="Duplicate grid optimizer registration"):
        register_grid_optimizer(TAG)(Other)

    assert GRID_OPTIMIZER_REGISTRY[TAG] is hot_gas_grid["HotGasGridOptimizer"]


def derive(
    page: dict[str, object], optimal: OptimalDerivationConfig
) -> tuple[OptimalScalesResult, float]:
    """Run the optimizer of the page on D2Q9 at a reference temperature of 4 theta."""
    lattice = cast(Any, page["fluid"]).lattice
    theta = float(lattice.reference_temperature)
    result = get_grid_optimizer(TAG).optimize(
        optimal_cfg=optimal,
        domain_length=None,
        obstacle_speeds=ObstacleSpeeds(),
        lattice=lattice,
        dim=2,
        parameters={"specific_heat_ratio": 1.4, "mach": 0.1, "reynolds": 100.0},
        reference=FlowReference(length=2.0, temperature=4.0 * theta),
        units=UnitSystem(name="lattice", symbols={}, conversion_to_SI=None),
    )
    return result, theta


def test_the_optimizer_derives_the_grid_that_the_tau_target_binds(
    page: dict[str, object], hot_gas_grid: dict[str, object]
) -> None:
    result, theta = derive(page, OptimalDerivationConfig(tau_target=0.8))
    u_l = 0.1 * math.sqrt(1.4 * theta)
    cells = math.ceil((0.8 - 0.5) * theta * 100.0 / u_l)
    plan = result.plan
    grid = present(plan.grid)

    assert plan.discretization_mode == "optimal"
    assert grid.counts == (cells, cells)
    assert grid.dx == pytest.approx(2.0 / cells)
    assert present(plan.time).dt == pytest.approx(grid.dx / 2.0)
    assert plan.conversion.C_T == pytest.approx(4.0)
    assert plan.lattice["u_l"] == pytest.approx(u_l)
    assert plan.lattice["tau1"] == pytest.approx(0.5 + u_l * cells / 100.0 / theta)
    assert plan.lattice["tau1"] >= 0.8
    assert plan.similarity.reynolds == 100.0
    assert plan.similarity.mach == 0.1
    assert result.audit[0] == "binding: tau_target"


def test_the_optimizer_refuses_a_case_whose_knobs_size_no_grid(
    page: dict[str, object], hot_gas_grid: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match="nothing sizes the grid"):
        derive(page, OptimalDerivationConfig())


# ---- the page as a whole ----


def neurde_imports(source: str) -> Iterator[tuple[str, str]]:
    """The ``(module, name)`` pairs that the neurde imports of a code name."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            if node.module.split(".")[0] == "neurde":
                for alias in node.names:
                    yield node.module, alias.name


def test_every_import_of_a_cell_and_a_block_is_a_public_name() -> None:
    text = PAGE.read_text()
    sources = [*CELL.findall(text), *ANY_BLOCK.findall(text)]
    imports = {pair for source in sources for pair in neurde_imports(source)}

    assert imports
    for module, name in imports:
        assert name in PUBLIC_API[module], f"{name} is not public in {module}"


def test_the_page_mentions_every_name_of_the_module() -> None:
    text = PAGE.read_text()
    missing = [
        name
        for name in PUBLIC_API["neurde.api.physics"]
        if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text)
    ]

    assert missing == []
