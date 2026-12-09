# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The page ``docs/api/subgrid.qmd`` says what its cells and its four plugins do.

The cells run as in ``test_tutorial_cells``. The plugin recipes of the page are static
blocks, so the test takes each block out of the page text and runs it, with the clean-up
that a plugin test needs: a plugin left in a registry would stay for the rest of the
session.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, fields
from typing import Any, cast

import neurde
import pytest
import torch
from neurde.api.boundaries import BoundaryConditions, PeriodicAxes
from neurde.api.config import (
    CaseConfig,
    DiscretizationConfig,
    LatticeConfig,
    SolverRunConfig,
    SpatialDiscretizationConfig,
    TemporalDiscretizationConfig,
)
from neurde.api.initialization import box_fractions, initial_state
from neurde.api.physics import (
    WeaklyCompressibleParameters,
    WeaklyCompressiblePhysicsConfig,
    constant_temperature,
)
from neurde.api.runtime import NeurdeProcessLog, single_process_config
from neurde.api.solvers import FiniteVolumeSolverConfig
from neurde.api.subgrid import (
    EDDY_CLOSURE_REGISTRY,
    EFFECTIVE_VISCOSITY_CONFIGS,
    EFFECTIVE_VISCOSITY_REGISTRY,
    GRADIENT_OPERATORS,
    SHOCK_VISCOSITY_CONFIGS,
    SHOCK_VISCOSITY_REGISTRY,
    BaseEddyClosure,
    BruggemanEffectiveViscosity,
    ClosureContext,
    DucrosSensor,
    EddyConfig,
    EffectiveViscosity,
    EffectiveViscosityConfigBase,
    GradientOperator,
    ShockViscosityConfigBase,
    SubgridConfig,
    register_eddy_closure,
    register_gradient_operator,
)
from neurde.runtime.run_checks import check_run_against_registries
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.subgrid.eddy import eddy_closure_class, get_eddy_closure
from neurde.solver.lbm.subgrid.eddy.gradient import GradientEddyViscosity
from neurde.subgrid.eddy import require_dimension
from pydantic import ValidationError
from tests.contracts.suite_scan import REPO_ROOT
from tests.contracts.test_tutorial_cells import API_GUIDES, run_cells
from tests.support.assertions import narrow
from tests.support.contexts import CPU64
from tests.support.physics import lattice

PAGE = API_GUIDES / "subgrid.qmd"
OPERATOR = "gradient_norm"
EDDY = "constant_time"
EFFECTIVE = "scaled"
SENSOR = "density_scaled"
CONSTANT = 0.5
LATTICE_THETA = 1 / 3
Page = dict[str, Any]
StepLattice = Callable[..., tuple[Any, torch.Tensor, Any]]


def plugin_source(tag: str) -> str:
    """The code of the plugin block ``# plugin: <tag>`` of the page."""
    block = re.compile(
        rf"^```python\n(# plugin: {tag}\n.*?)^```", re.DOTALL | re.MULTILINE
    )
    found = block.findall(PAGE.read_text())
    assert len(found) == 1, f"the page holds exactly one {tag} block"
    return found[0]


def take_away(tag: str) -> None:
    """Remove what the block ``tag`` registered, in every registry it fills."""
    if tag == "operator":
        GRADIENT_OPERATORS.pop(OPERATOR, None)
        EDDY_CLOSURE_REGISTRY.pop(OPERATOR, None)
    elif tag == "eddy":
        EDDY_CLOSURE_REGISTRY.pop(EDDY, None)
    elif tag == "effective":
        EFFECTIVE_VISCOSITY_CONFIGS.models.pop(EFFECTIVE, None)
        EFFECTIVE_VISCOSITY_REGISTRY.pop(EFFECTIVE, None)
    else:
        SHOCK_VISCOSITY_CONFIGS.models.pop(SENSOR, None)
        SHOCK_VISCOSITY_REGISTRY.pop(SENSOR, None)


@contextmanager
def registered_plugin(tag: str) -> Generator[dict[str, object]]:
    """Run the block ``tag`` of the page, and take what it registered away after."""
    namespace: dict[str, object] = {"__name__": f"plugin_{tag}"}
    try:
        source = compile(
            plugin_source(tag), f"api-subgrid plugin {tag}", "exec", dont_inherit=True
        )
        exec(source, namespace)  # noqa: S102
        yield namespace
    finally:
        take_away(tag)


@pytest.fixture(scope="module")
def page() -> Page:
    """The namespace that the cells of the page leave."""
    return cast(Page, run_cells(PAGE.read_text(), PAGE.stem))


@pytest.fixture
def operator() -> Iterator[dict[str, object]]:
    """The gradient operator of the page, registered for one test."""
    with registered_plugin("operator") as namespace:
        yield namespace


@pytest.fixture
def eddy() -> Iterator[dict[str, object]]:
    """The eddy closure class of the page, registered for one test."""
    with registered_plugin("eddy") as namespace:
        yield namespace


@pytest.fixture
def effective() -> Iterator[dict[str, object]]:
    """The effective viscosity of the page, registered for one test."""
    with registered_plugin("effective") as namespace:
        yield namespace


@pytest.fixture
def sensor() -> Iterator[dict[str, object]]:
    """The sensor of the page, registered for one test."""
    with registered_plugin("sensor") as namespace:
        yield namespace


def step_lattice(
    page: Page, subgrid: dict[str, Any], porosity: float | None = None
) -> tuple[Any, torch.Tensor, Any]:
    """The solver, the painted velocity and the stepped fields of the page's box."""
    return cast(StepLattice, page["step_lattice"])(subgrid, porosity)


def viscous_time(page: Page, subgrid: dict[str, Any]) -> torch.Tensor:
    """The viscous time of the first step of the page's box under *subgrid*."""
    _, _, stepped = step_lattice(page, subgrid)
    return stepped.mesoscopic["viscous_time_F"]


def uniform(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """A gas at rest with density 1 and pressure 1."""
    return {
        "density": torch.ones_like(x),
        "velocity": torch.zeros_like(x),
        "pressure": torch.ones_like(x),
    }


def step_uniform_gas(page: Page, subgrid: dict[str, Any]) -> Any:
    """Step the page's Sod tube from a uniform gas at rest under *subgrid*."""
    run_cfg = cast(Callable[[dict[str, Any]], SolverRunConfig], page["sod_run"])(
        subgrid
    )
    solver = neurde.build_solver(
        run_cfg,
        logger=NeurdeProcessLog.null("test"),
        process_config=single_process_config(device="cpu"),
    )
    with torch.no_grad():
        return solver(
            initial_state(solver, run_cfg, uniform), pred_length=3, save_results=False
        )


def finite_volume_run(subgrid: dict[str, Any]) -> SolverRunConfig:
    """The run of a doubly periodic isothermal box for the finite-volume solver."""
    case = CaseConfig(
        id="subgrid_guide_fv",
        group=None,
        units="lattice",
        discretization=DiscretizationConfig(
            spatial=SpatialDiscretizationConfig(
                grid=[16, 16], length=[16.0, 16.0], unit="-"
            ),
            temporal=TemporalDiscretizationConfig(
                type="adaptive", grid=20, length=3.0, unit="-"
            ),
        ),
        physics=WeaklyCompressiblePhysicsConfig(
            parameters=WeaklyCompressibleParameters(mach=0.1, reynolds=10)
        ),
        subgrid=SubgridConfig.model_validate(subgrid),
        lattice=LatticeConfig(type="D2Q9"),
        solver=FiniteVolumeSolverConfig(cfl=0.15),
        boundary_conditions=BoundaryConditions(Periodic=PeriodicAxes(axes=("x", "y"))),
    )
    return SolverRunConfig(case=case)


def step_finite_volume_box(subgrid: dict[str, Any]) -> Any:
    """Step a doubly periodic isothermal box with the finite-volume solver."""
    run_cfg = finite_volume_run(subgrid)
    solver = neurde.build_solver(
        run_cfg,
        logger=NeurdeProcessLog.null("test"),
        process_config=single_process_config(device="cpu"),
    )

    solver = kinetic_solver_of(solver)

    def flow(x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor | float]:
        x, y = (2 * math.pi * s for s in box_fractions(solver, x, y))
        density = torch.ones_like(x)
        return {
            "density": density,
            "velocity": 0.05 * torch.stack([torch.sin(y), torch.sin(x)], dim=-1),
            "temperature": constant_temperature(
                solver.physics, density[None, None]
            ).item(),
        }

    with torch.no_grad():
        return solver(initial_state(solver, run_cfg, flow), pred_length=3)


# --- the cells of the page


def test_the_block_of_the_page_validates_into_the_models_it_names(page: Page) -> None:
    block = narrow(page["block"], SubgridConfig)

    assert block.eddy == EddyConfig(type="wale", constant=0.5)
    assert type(block.effective).__name__ == "BruggemanEffectiveViscosity"
    assert type(block.shock).__name__ == "DucrosSensor"
    effective = narrow(block.effective, BruggemanEffectiveViscosity)
    shock = narrow(block.shock, DucrosSensor)
    assert (effective.exponent, effective.porosity_floor) == (0.5, 1e-3)
    assert (shock.order, shock.vorticity_weight) == (1, 100.0)


def test_the_config_refusals_of_the_page_are_the_ones_it_prints(page: Page) -> None:
    refusals = cast(dict[str, Callable[[], object]], page["config_refusals"])
    messages: dict[str, str] = {}
    for name, build in refusals.items():
        with pytest.raises(ValidationError) as caught:
            build()
        messages[name] = caught.value.errors()[0]["msg"]

    assert messages["an eddy closure without a constant"].endswith(
        "wale needs a constant"
    )
    assert (
        "finds its constant from the flow"
        in messages["a dynamic closure with a constant"]
    )
    assert (
        "unknown effective viscosity type 'no_such'"
        in messages["an effective viscosity nobody registered"]
    )
    assert "ends in 1" in messages["a net that ends in two channels"]
    assert messages["a sensor with a negative coefficient"] == (
        "Input should be greater than or equal to 0"
    )
    assert messages["a derivative of order 3"] == "Input should be 1 or 2"


def test_wale_and_vreman_give_no_viscosity_in_a_pure_shear(page: Page) -> None:
    shear, rotation = page["shear"], page["rotation"]

    for name in ("wale", "vreman"):
        frequency = GRADIENT_OPERATORS[name].frequency
        assert frequency(shear, page["numeric"]).abs().max().item() == 0.0
        assert frequency(rotation, page["numeric"]).min().item() > 0.0
    assert GRADIENT_OPERATORS["sigma"].dimensions == frozenset({3})
    assert GRADIENT_OPERATORS["wale"].dimensions is None
    assert all(
        isinstance(operator, GradientOperator)
        for operator in GRADIENT_OPERATORS.values()
    )


def test_the_wale_closure_adds_what_the_registered_frequency_gives(page: Page) -> None:
    added = page["added"]
    recorded = page["recorded"]

    assert type(page["closure"]) is GradientEddyViscosity
    assert page["hand_error"] < 1e-12
    assert page["theta"] == pytest.approx(LATTICE_THETA)
    torch.testing.assert_close(
        recorded["viscous_time_F"], added + page["base"], rtol=0.0, atol=1e-15
    )


def test_a_porosity_scales_the_viscous_time_by_its_power(page: Page) -> None:
    assert page["ratio"] == pytest.approx(page["porosity"] ** -0.5, rel=1e-12)


def test_the_build_refusals_of_the_page_are_the_ones_it_prints(page: Page) -> None:
    refusals = cast(dict[str, dict[str, Any]], page["build_refusals"])
    messages: dict[str, str] = {}
    for name, subgrid in refusals.items():
        with pytest.raises(ValueError) as caught:
            step_lattice(page, subgrid)
        messages[name] = str(caught.value)

    assert (
        "Unknown eddy closure 'no_such'"
        in messages["an eddy closure nobody registered"]
    )
    assert "'wale'" in messages["an eddy closure nobody registered"]
    assert "needs one in [3]" in messages["sigma in two dimensions"]


def test_the_pressure_sensor_of_the_page_acts_beside_the_step(page: Page) -> None:
    pressure = page["pressure"]
    mu = page["mu"]

    def curvature(left: float, here: float, right: float) -> float:
        return abs((left - 2 * here + right) / (left + 2 * here + right)) / 3

    assert tuple(mu.shape) == (1, 1, 16)
    assert [i for i, value in enumerate(mu[0, 0].tolist()) if value != 0.0] == [7, 8]
    assert mu[0, 0, 7].item() == pytest.approx(0.5 * curvature(1.0, 1.0, 0.1))
    assert mu[0, 0, 8].item() == pytest.approx(0.5 * curvature(1.0, 0.1, 0.1))
    assert pressure[0, 0, 7].item() == 1.0
    assert {"pressure_sensor", "ducros_sensor"} <= set(SHOCK_VISCOSITY_REGISTRY)
    assert "added_time" not in page["without"].mesoscopic
    assert page["with_sensor"].mesoscopic["added_time"].max().item() > 0.0
    assert page["shift"].item() > 0.0


# --- the registries and the closure context of the page


def test_the_registries_cell_builds_a_closure_from_a_closure_context(
    page: Page,
) -> None:
    context = narrow(page["closure_context"], ClosureContext)
    closure = narrow(page["bruggeman"], EffectiveViscosity)
    after = cast(torch.Tensor, page["tau_after"])

    assert {"bruggeman", "tau_net"} <= set(EFFECTIVE_VISCOSITY_REGISTRY)
    assert {
        "smagorinsky",
        "dynamic_gradient_smagorinsky",
        "wale",
        "vreman",
        "sigma",
    } <= set(EDDY_CLOSURE_REGISTRY)
    assert [field.name for field in fields(ClosureContext)] == [
        "numeric",
        "lattice_config",
        "lattice",
        "logger",
        "context",
        "device",
        "site",
    ]
    assert closure.numeric is context.numeric
    torch.testing.assert_close(
        after, torch.full_like(after, 0.5 + 0.3 * 0.6**-0.5), rtol=1e-12, atol=0.0
    )
    with pytest.raises(FrozenInstanceError):
        setattr(context, "device", torch.device("cpu"))  # noqa: B010


# --- the registries at import

FRESH_REGISTRIES = """
import json

from neurde.api.subgrid import (
    SHOCK_VISCOSITY_REGISTRY,
    EDDY_CLOSURE_REGISTRY,
    EFFECTIVE_VISCOSITY_REGISTRY,
)

print(
    json.dumps(
        [
            sorted(EDDY_CLOSURE_REGISTRY),
            sorted(EFFECTIVE_VISCOSITY_REGISTRY),
            sorted(SHOCK_VISCOSITY_REGISTRY),
        ]
    )
)
"""


def test_the_import_of_the_module_fills_the_three_class_registries() -> None:
    done = subprocess.run(
        [sys.executable, "-c", FRESH_REGISTRIES],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO_ROOT,
    )
    eddy, effective, shock = json.loads(done.stdout.splitlines()[-1])

    assert eddy == [
        "dynamic_gradient_smagorinsky",
        "sigma",
        "smagorinsky",
        "vreman",
        "wale",
    ]
    assert effective == ["bruggeman", "tau_net"]
    assert shock == ["ducros_sensor", "pressure_sensor"]


def test_a_gradient_operator_of_a_plugin_becomes_an_eddy_closure_at_the_first_lookup(
    operator: dict[str, object],
) -> None:
    del operator

    assert OPERATOR in GRADIENT_OPERATORS
    assert OPERATOR not in EDDY_CLOSURE_REGISTRY
    assert eddy_closure_class(OPERATOR) is GradientEddyViscosity
    assert EDDY_CLOSURE_REGISTRY[OPERATOR] is GradientEddyViscosity


# --- the gradient operator of the page


def test_the_operator_block_registers_one_name_with_its_dimensions(
    operator: dict[str, object], page: Page
) -> None:
    function = operator["gradient_norm"]

    registered = GRADIENT_OPERATORS[OPERATOR]
    assert registered.frequency is function
    assert registered.dimensions == frozenset({2})
    shear = page["shear"]
    assert registered.frequency(shear, page["numeric"]).shape == (1, 1, 4, 4)
    assert registered.frequency(shear, page["numeric"]).unique().tolist() == [1.0]
    assert registered.frequency(
        page["rotation"], page["numeric"]
    ).unique().tolist() == [pytest.approx(math.sqrt(2))]


def test_the_operator_registers_twice_and_refuses_another_function(
    operator: dict[str, object],
) -> None:
    function = cast(Callable[..., torch.Tensor], operator["gradient_norm"])

    assert register_gradient_operator(OPERATOR, dimensions={2})(function) is function
    with pytest.raises(ValueError, match=OPERATOR):
        register_gradient_operator(OPERATOR, dimensions={2})(lambda g, n: g)
    with pytest.raises(ValueError, match=OPERATOR):
        register_gradient_operator(OPERATOR, dimensions={3})(function)


def test_the_operator_is_an_eddy_viscosity_of_the_lattice_step(
    operator: dict[str, object], page: Page
) -> None:
    del operator
    solver, painted, stepped = step_lattice(
        page, {"eddy": {"type": OPERATOR, "constant": CONSTANT}}
    )

    assert type(solver.subgrid.eddy) is GradientEddyViscosity
    norm = (
        torch.stack(
            [
                torch.stack(
                    [page["central"](painted[:, i], 1 + j) for j in range(2)], dim=1
                )
                for i in range(2)
            ],
            dim=1,
        )
        .pow(2)
        .sum(dim=(1, 2))
        .sqrt()
    )
    expected = CONSTANT**2 * norm / LATTICE_THETA
    torch.testing.assert_close(
        stepped.mesoscopic["subgrid_time_scale"][:, 0],
        expected,
        rtol=1e-12,
        atol=0.0,
    )


def test_the_operator_is_an_eddy_viscosity_of_the_finite_volume_step(
    operator: dict[str, object],
) -> None:
    del operator
    plain = step_finite_volume_box({})
    closed = step_finite_volume_box({"eddy": {"type": OPERATOR, "constant": CONSTANT}})

    assert "added_time" not in plain.mesoscopic
    added = closed.mesoscopic["added_time"]
    assert float(added.min()) > 0.0
    torch.testing.assert_close(
        closed.mesoscopic["viscous_time_ft"].mean() - added.mean(),
        plain.mesoscopic["viscous_time_ft"].mean(),
        rtol=1e-12,
        atol=0.0,
    )


def test_the_operator_is_refused_in_a_dimension_it_does_not_act_in(
    operator: dict[str, object],
) -> None:
    del operator
    config = EddyConfig(type=OPERATOR, constant=CONSTANT)

    require_dimension(OPERATOR, 2)
    assert eddy_closure_class(OPERATOR) is GradientEddyViscosity
    with pytest.raises(ValueError, match=r"needs one in \[2\]"):
        get_eddy_closure(config, CPU64, lattice("D3Q27"))


# --- the eddy closure class of the page


def test_the_eddy_block_registers_a_class_the_solver_builds(
    eddy: dict[str, object], page: Page
) -> None:
    closure = cast(type[BaseEddyClosure], eddy["ConstantTimeEddy"])
    base = viscous_time(page, {})

    assert issubclass(closure, BaseEddyClosure)
    assert EDDY_CLOSURE_REGISTRY[EDDY] is closure
    solver, _, stepped = step_lattice(page, {"eddy": {"type": EDDY, "constant": 0.25}})
    assert type(solver.subgrid.eddy) is closure
    torch.testing.assert_close(
        stepped.mesoscopic["viscous_time_F"], base + 0.25, rtol=0.0, atol=1e-15
    )


def test_the_eddy_decorator_refuses_what_the_page_says_it_refuses(
    eddy: dict[str, object],
) -> None:
    closure = cast(type[BaseEddyClosure], eddy["ConstantTimeEddy"])

    class NotAClosure:
        pass

    class Other(BaseEddyClosure):
        pass

    assert register_eddy_closure(EDDY)(closure) is closure
    with pytest.raises(TypeError, match="NotAClosure"):
        register_eddy_closure("not_a_closure_for_guide")(NotAClosure)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match=EDDY):
        register_eddy_closure(EDDY)(Other)
    assert "not_a_closure_for_guide" not in EDDY_CLOSURE_REGISTRY


def test_the_finite_volume_step_refuses_an_eddy_class(eddy: dict[str, object]) -> None:
    del eddy

    run_cfg = finite_volume_run({"eddy": {"type": EDDY, "constant": 0.25}})

    with pytest.raises(ValueError, match="not a closure of the velocity gradient"):
        check_run_against_registries(run_cfg)


# --- the effective viscosity of the page


def test_the_effective_block_registers_one_tag_in_both_registries(
    effective: dict[str, object],
) -> None:
    config = cast(
        type[EffectiveViscosityConfigBase], effective["ScaledViscosityConfig"]
    )

    assert EFFECTIVE_VISCOSITY_CONFIGS.models[EFFECTIVE] is config
    assert issubclass(config, EffectiveViscosityConfigBase)
    assert EFFECTIVE_VISCOSITY_REGISTRY[EFFECTIVE] is effective["ScaledViscosity"]
    block = SubgridConfig.model_validate(
        {"effective": {"type": EFFECTIVE, "factor": 3.0}}
    )
    assert isinstance(block.effective, config)
    with pytest.raises(ValidationError):
        cast(Callable[..., object], config)(factor=0.0)


def test_the_effective_viscosity_triples_the_viscous_time(
    effective: dict[str, object], page: Page
) -> None:
    del effective
    base = viscous_time(page, {}).item()
    _, _, stepped = step_lattice(
        page, {"effective": {"type": EFFECTIVE, "factor": 3.0}}
    )

    torch.testing.assert_close(
        stepped.mesoscopic["viscous_time_F"].mean() / base,
        torch.tensor(3.0, dtype=torch.float64),
        rtol=1e-12,
        atol=0.0,
    )


def test_the_solver_hands_a_closure_context_to_the_class_of_the_page(
    effective: dict[str, object], page: Page
) -> None:
    config = cast(Callable[..., Any], effective["ScaledViscosityConfig"])
    context = narrow(page["closure_context"], ClosureContext)

    closure = EFFECTIVE_VISCOSITY_REGISTRY[EFFECTIVE](config(factor=3.0), context)

    assert closure.numeric is context.numeric
    tau = closure(
        page["medium_fields"],
        dist_label="F",
        time_scale=torch.full((1, 1, 4, 4), 0.8, dtype=torch.float64),
    )
    torch.testing.assert_close(tau, torch.full_like(tau, 0.5 + 0.3 * 3.0))


def test_a_tag_with_a_model_and_no_class_fails_when_the_solver_builds(
    effective: dict[str, object], page: Page
) -> None:
    del effective
    EFFECTIVE_VISCOSITY_REGISTRY.pop(EFFECTIVE)

    with pytest.raises(ValueError, match="Unknown effective viscosity 'scaled'"):
        step_lattice(page, {"effective": {"type": EFFECTIVE, "factor": 3.0}})


def test_a_tag_with_a_class_and_no_model_fails_when_a_case_names_it(
    effective: dict[str, object],
) -> None:
    del effective
    del EFFECTIVE_VISCOSITY_CONFIGS.models[EFFECTIVE]

    with pytest.raises(ValidationError, match="unknown effective viscosity type"):
        SubgridConfig.model_validate({"effective": {"type": EFFECTIVE, "factor": 3.0}})


# --- the sensor of the page


def test_the_sensor_block_registers_one_tag_in_both_registries(
    sensor: dict[str, object],
) -> None:
    config = cast(type[ShockViscosityConfigBase], sensor["DensityScaledConfig"])

    assert SHOCK_VISCOSITY_CONFIGS.models[SENSOR] is config
    assert issubclass(config, ShockViscosityConfigBase)
    assert SHOCK_VISCOSITY_REGISTRY[SENSOR] is sensor["DensityScaledSensor"]
    block = SubgridConfig.model_validate({"shock": {"type": SENSOR, "factor": 3.0}})
    assert isinstance(block.shock, config)
    with pytest.raises(ValidationError):
        cast(Callable[..., object], config)(factor=-1.0)


def test_the_sensor_viscosity_is_its_factor_times_the_density(
    sensor: dict[str, object],
) -> None:
    config = cast(Callable[..., Any], sensor["DensityScaledConfig"])
    instance = SHOCK_VISCOSITY_REGISTRY[SENSOR](config(factor=3.0))
    density = torch.full((1, 1, 4), 0.5)

    mu = instance.viscosity(
        {"rho": density},
        mass_observable="rho",
        pressure=torch.ones_like(density),
        spacings=[1.0],
        periodic=[False],
        dt=1.0,
        eps=1e-12,
    )

    torch.testing.assert_close(mu, 3.0 * density)


def test_the_sensor_adds_three_times_the_density_over_the_pressure(
    sensor: dict[str, object], page: Page
) -> None:
    del sensor
    stepped = step_uniform_gas(page, {"shock": {"type": SENSOR, "factor": 3.0}})

    torch.testing.assert_close(
        stepped.mesoscopic["added_time"],
        torch.full_like(stepped.mesoscopic["added_time"], 3.0),
        rtol=1e-9,
        atol=0.0,
    )


def test_a_tag_with_a_model_and_no_class_fails_when_a_sensor_is_built(
    sensor: dict[str, object], page: Page
) -> None:
    del sensor
    SHOCK_VISCOSITY_REGISTRY.pop(SENSOR)

    with pytest.raises(ValueError, match="Unknown shock viscosity 'density_scaled'"):
        step_uniform_gas(page, {"shock": {"type": SENSOR, "factor": 3.0}})


def test_a_sensor_class_with_no_model_is_refused_when_a_case_names_it(
    sensor: dict[str, object],
) -> None:
    del sensor
    del SHOCK_VISCOSITY_CONFIGS.models[SENSOR]

    with pytest.raises(ValidationError, match="unknown shock viscosity type"):
        SubgridConfig.model_validate({"shock": {"type": SENSOR, "factor": 3.0}})


# --- the plugins leave no trace


@pytest.mark.parametrize("tag", ["operator", "eddy", "effective", "sensor"])
def test_a_plugin_leaves_no_trace_once_it_is_taken_away(tag: str) -> None:
    with registered_plugin(tag):
        assert (
            OPERATOR in GRADIENT_OPERATORS
            or EDDY in EDDY_CLOSURE_REGISTRY
            or EFFECTIVE in EFFECTIVE_VISCOSITY_CONFIGS.models
            or SENSOR in SHOCK_VISCOSITY_CONFIGS.models
        )

    assert OPERATOR not in GRADIENT_OPERATORS
    assert OPERATOR not in EDDY_CLOSURE_REGISTRY
    assert EDDY not in EDDY_CLOSURE_REGISTRY
    assert EFFECTIVE not in EFFECTIVE_VISCOSITY_CONFIGS.models
    assert EFFECTIVE not in EFFECTIVE_VISCOSITY_REGISTRY
    assert SENSOR not in SHOCK_VISCOSITY_CONFIGS.models
    assert SENSOR not in SHOCK_VISCOSITY_REGISTRY
    with pytest.raises(ValueError, match="Unknown eddy closure"):
        eddy_closure_class(OPERATOR)
