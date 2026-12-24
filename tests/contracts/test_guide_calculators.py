# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The page ``docs/api/calculators.qmd`` says what its cells and its plugin do.

The cells run as in ``test_tutorial_cells``. The two plugin recipes of the page are static
blocks, so the test takes a block out of the page text and runs it, with the clean-up that a
plugin test needs: a plugin left in the registries would stay for the rest of the session.
Both registries are plain dicts in ``neurde.api.calculators``, and neither has a method that
removes a tag, so the clean-up pops the tag from ``CALCULATOR_CONFIGS.models`` and
``CALCULATOR_REGISTRY``. A run block of the page records the first plugin, which declares its
unit with ``unit_dimensions``. A run block of the second plugin, which differentiates, checks it
against the derivative of a smooth field.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import re
import subprocess
import sys
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from neurde.api.calculators import (
    CALCULATOR_CONFIGS,
    CALCULATOR_REGISTRY,
    AnyCalculatorConfig,
    BaseCalculator,
    Calculator,
    CalculatorConfig,
    ChannelDims,
    Kind,
    NeqConfig,
    SpatialDerivativeHost,
    build_calculator,
    host_partials,
)
from neurde.api.collisions import EntropicMLPCollision, ThresholdFilterConfig
from neurde.api.core import Fields, UnitDimension
from neurde.api.solvers import BaseSolver
from pydantic import TypeAdapter, ValidationError
from tests.contracts.test_tutorial_cells import API_GUIDES, run_cells
from tests.support.assertions import narrow
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.lbm import lbm_solver
from tests.support.solvers import solver_for

PAGE = API_GUIDES / "calculators.qmd"
TAG = "kinetic_energy"
SLOPE = "density_slope"
StepWith = Callable[..., dict[str, Any]]
ENERGY_DENSITY = UnitDimension(mass=1, length=(2, -1), time=-2, composite="energy")
BLOCKS: TypeAdapter[Any] = TypeAdapter(AnyCalculatorConfig)


def block_source(kind: str, tag: str) -> str:
    """The code of the ``# <kind>: <tag>`` block of the page."""
    pattern = re.compile(
        rf"^```python\n(# {kind}: {tag}\n.*?)^```", re.DOTALL | re.MULTILINE
    )
    found = pattern.findall(PAGE.read_text())
    assert len(found) == 1, f"the page holds exactly one {kind} block of {tag}"
    return found[0]


def plugin_source() -> str:
    """The code of the plugin block of the page."""
    return block_source("plugin", TAG)


def run_source() -> str:
    """The code of the block of the page that records the plugin."""
    return block_source("run", TAG)


@contextmanager
def registered_plugin(tag: str = TAG) -> Generator[dict[str, object]]:
    """Run the plugin block of a tag, and take what it registered away after."""
    namespace: dict[str, object] = {"__name__": f"plugin_{tag}"}
    try:
        source = compile(
            block_source("plugin", tag),
            f"api-calculators {tag}",
            "exec",
            dont_inherit=True,
        )
        exec(source, namespace)  # noqa: S102
        yield namespace
    finally:
        CALCULATOR_CONFIGS.models.pop(tag, None)
        CALCULATOR_REGISTRY.pop(tag, None)


@pytest.fixture(scope="module")
def page() -> dict[str, object]:
    """The namespace that the cells of the page leave."""
    return run_cells(PAGE.read_text(), PAGE.stem)


@pytest.fixture
def energy() -> Iterator[dict[str, object]]:
    """The plugin of the page, registered for one test."""
    with registered_plugin() as namespace:
        yield namespace


@pytest.fixture
def slope() -> Iterator[dict[str, object]]:
    """The plugin of the page that differentiates, registered for one test."""
    with registered_plugin(SLOPE) as namespace:
        yield namespace


def refusal_messages(refusals: dict[str, Callable[[], object]]) -> dict[str, str]:
    """The first message of each refusal of a cell."""
    messages: dict[str, str] = {}
    for name, build in refusals.items():
        with pytest.raises(ValidationError) as caught:
            build()
        messages[name] = caught.value.errors()[0]["msg"]
    return messages


def test_the_cell_lists_the_calculators_that_the_module_registers(
    page: dict[str, object],
) -> None:
    tags = sorted(CALCULATOR_CONFIGS.models)
    block = narrow(page["block"], NeqConfig)

    assert len(tags) == 13
    assert tags == sorted(CALCULATOR_REGISTRY)
    assert (block.type, block.dist_label, block.variations) == ("neq", "F", ["L2"])


def test_the_refusals_of_the_configs_cell_are_the_ones_it_prints(
    page: dict[str, object],
) -> None:
    refusals = cast(dict[str, Callable[[], object]], page["refusals"])
    messages = refusal_messages(refusals)

    assert messages["unknown reduction"] == "Input should be 'abs', 'L1' or 'L2'"
    assert messages["misplaced reduction"] == "Input should be 'abs', 'L1' or 'L2'"
    assert messages["cutoff above one"] == "Input should be less than 1"
    assert messages["unknown tag"].startswith(
        "Value error, unknown calculator type 'nope'; the registered "
    )


def test_a_calculator_of_the_contract_cell_computes_what_it_declares(
    page: dict[str, object],
) -> None:
    calculator = cast(Any, page["calculator"])
    computed = cast(dict[str, torch.Tensor], page["computed"])

    assert calculator.labels() == list(computed)
    assert {label: tuple(value.shape) for label, value in computed.items()} == {
        "density_twice": (1, 1, 4, 4),
        "momentum": (1, 2, 4, 4),
    }
    assert calculator.output_channels(ChannelDims(D=2, Q=9)) == 3
    assert calculator.output_channels(ChannelDims(D=3, Q=27)) == 4
    assert [str(output.kind) for output in calculator.outputs()] == [
        "scalar",
        "vector",
    ]
    assert page["Kind"] is Kind
    assert TAG not in CALCULATOR_REGISTRY
    assert "momentum" not in CALCULATOR_CONFIGS.models


def test_the_composite_cell_builds_a_runner_and_refuses_what_the_page_says(
    page: dict[str, object],
) -> None:
    neq = cast(Any, page["neq"])
    runner = narrow(page["runner"], Calculator)
    computed = cast(dict[str, torch.Tensor], page["runner_computed"])
    dims = ChannelDims(D=2, Q=3)

    assert type(neq).__name__ == "NonEquilibrium"
    assert type(neq) is CALCULATOR_REGISTRY["neq"]
    assert "momentum" not in CALCULATOR_REGISTRY
    assert neq.labels() == ["Fneq_L2"]
    assert runner.feature_labels == ["density", "Fneq", "Fneq_L2"]
    assert {label: tuple(value.shape) for label, value in computed.items()} == {
        "Fneq": (1, 3, 4, 4),
        "Fneq_L2": (1, 1, 4, 4),
    }
    assert [runner.channels(label, dims) for label in runner.feature_labels] == [
        None,
        3,
        1,
    ]
    with pytest.raises(ValueError, match=r"emit \['Fneq'\] more than once"):
        Calculator(["neq", "neq"])
    with pytest.raises(KeyError, match="momentum"):
        build_calculator(narrow(page["MomentumConfig"], type)())


def test_a_calculator_of_one_field_emits_the_reductions_that_its_config_lists(
    page: dict[str, object],
) -> None:
    config = cast(Callable[..., object], page["DoubledConfig"])
    calculator = cast(Callable[[object], Any], page["Doubled"])
    flow = narrow(page["flow"], Fields)
    dims = ChannelDims(D=2, Q=9)

    plain = calculator(config())
    norm = calculator(config(variations=["L2"]))
    both = calculator(config(variations=["abs", "L2"]))

    assert plain.labels() == ["doubled"]
    assert norm.labels() == ["doubled_L2"]
    assert both.labels() == ["doubled_abs", "doubled_L2"]
    assert [str(output.kind) for output in both.outputs()] == ["vector", "scalar"]
    assert [plain.output_channels(dims), norm.output_channels(dims)] == [2, 1]
    assert both.output_channels(dims) == 3
    computed = both.compute(flow, None)
    torch.testing.assert_close(computed["doubled_abs"], torch.full((1, 2, 4, 4), 6.0))
    torch.testing.assert_close(
        computed["doubled_L2"], torch.full((1, 1, 4, 4), 72.0**0.5)
    )
    assert Kind.VECTOR.channels(ChannelDims(D=3, Q=27), featurized=False) == 3
    assert "doubled" not in CALCULATOR_REGISTRY


def test_the_run_of_the_page_records_the_mach_number_of_its_gas(
    page: dict[str, object],
) -> None:
    mach = cast(torch.Tensor, page["mach"])
    speed, gamma = cast(float, page["SPEED"]), cast(float, page["GAMMA"])

    assert tuple(mach.shape) == (1, 1, 16)
    assert float(mach.mean()) == pytest.approx(speed / gamma**0.5, rel=1e-6)


def test_the_refusals_of_the_run_cell_are_the_ones_it_prints(
    page: dict[str, object],
) -> None:
    calculated_run = cast(Callable[..., object], page["calculated_run"])
    step_with = cast(StepWith, page["step_with"])

    with pytest.raises(ValidationError) as caught:
        calculated_run([{"type": "mach", "variations": ["L2"]}])
    assert caught.value.errors()[0]["msg"] == "Input should be a valid string"
    with pytest.raises(ValueError, match=r"emit \['mach'\] more than once"):
        step_with(["mach", "mach"])


def test_the_plugin_block_registers_one_tag_in_both_registries(
    energy: dict[str, object],
) -> None:
    config = narrow(energy["KineticEnergyConfig"], type)
    calculator = narrow(energy["KineticEnergy"], type)

    assert CALCULATOR_CONFIGS.models[TAG] is config
    assert issubclass(config, CalculatorConfig)
    assert CALCULATOR_REGISTRY[TAG] is calculator
    assert TAG in sorted(CALCULATOR_REGISTRY)
    assert getattr(calculator, "label") == TAG  # noqa: B009
    assert config.differentiates is False


def test_the_plugin_calculator_computes_its_field_from_the_density_and_velocity(
    energy: dict[str, object],
) -> None:
    config = cast(Callable[..., object], energy["KineticEnergyConfig"])
    calculator = cast(Callable[[object], Any], energy["KineticEnergy"])(
        config(scale=2.0)
    )
    assert energy["Fields"] is Fields
    fields = Fields.build(
        catalog=None,
        observables={
            "density": torch.full((1, 1, 3), 2.0),
            "velocity": torch.tensor([[[1.0, 2.0, 3.0], [4.0, 4.0, 4.0]]]),
        },
    )

    computed = calculator.compute(fields, None)

    assert calculator.labels() == [TAG]
    assert [(item.partition, item.name) for item in calculator.requires()] == [
        ("observables", "density"),
        ("observables", "velocity"),
    ]
    assert tuple(computed[TAG].shape) == (1, 1, 3)
    torch.testing.assert_close(
        computed[TAG], 2.0 * 2.0 * torch.tensor([[[17.0, 20.0, 25.0]]])
    )


def test_a_calculator_set_that_names_the_plugin_by_tag_computes_its_field(
    energy: dict[str, object],
) -> None:
    del energy
    fields = Fields.build(
        catalog=None,
        observables={
            "density": torch.ones(1, 1, 4, 4),
            "velocity": torch.full((1, 2, 4, 4), 0.5),
        },
    )
    computed = Calculator([TAG]).compute(fields, None)  # ty: ignore[invalid-argument-type]

    assert list(computed) == [TAG]
    torch.testing.assert_close(computed[TAG], torch.full((1, 1, 4, 4), 0.25))


def test_build_calculator_finds_the_plugin_by_the_tag_of_its_config(
    energy: dict[str, object],
) -> None:
    config = cast(Callable[..., CalculatorConfig], energy["KineticEnergyConfig"])
    calculator = narrow(energy["KineticEnergy"], type)

    built = build_calculator(config(scale=2.0))

    assert type(built) is calculator
    assert getattr(built, "label") == TAG  # noqa: B009
    assert energy["Kind"] is Kind
    assert [str(output.kind) for output in built.outputs()] == ["scalar"]


def test_the_plugin_is_a_configured_entry_of_a_learned_input(
    energy: dict[str, object],
) -> None:
    config = narrow(energy["KineticEnergyConfig"], type)

    block = EntropicMLPCollision.model_validate(
        {
            "type": "entropic",
            "method": "mlp",
            "layer_widths": [-1, 1],
            "input_observables": [{"type": TAG, "scale": 3.0}],
        }
    )

    assert isinstance(block.input_observables, list)
    function = narrow(block.input_observables[0], config)
    assert getattr(function, "scale") == 3.0  # noqa: B009


def test_the_plugin_declares_the_unit_of_its_output(
    energy: dict[str, object],
) -> None:
    del energy

    assert Calculator([TAG]).unit_dimensions() == {TAG: ENERGY_DENSITY}
    assert Calculator(["vorticity", "neq"]).unit_dimensions() == {}


def test_a_run_records_the_plugin_with_the_unit_that_it_declares(
    page: dict[str, object], energy: dict[str, object]
) -> None:
    del energy
    namespace = dict(page)
    printed = io.StringIO()
    source = compile(run_source(), "api-calculators run", "exec", dont_inherit=True)
    with contextlib.redirect_stdout(printed):
        exec(source, namespace)  # noqa: S102

    recorded = cast(torch.Tensor, namespace["energy"])
    speed = cast(float, page["SPEED"])
    assert printed.getvalue() == "(1, 1, 16) 0.1250\n"
    assert tuple(recorded.shape) == (1, 1, 16)
    torch.testing.assert_close(
        recorded, torch.full((1, 1, 16), 0.5 * speed**2, dtype=recorded.dtype)
    )


def test_a_run_refuses_the_plugin_as_a_recorded_variable_when_it_declares_no_unit(
    page: dict[str, object], energy: dict[str, object]
) -> None:
    calculator = cast(type[BaseCalculator[Any]], energy["KineticEnergy"])
    silent = cast(
        type[BaseCalculator[Any]],
        type("Silent", (calculator,), {"unit_dimensions": lambda self: {}}),
    )
    step_with = cast(StepWith, page["step_with"])
    CALCULATOR_REGISTRY[TAG] = silent
    try:
        with pytest.raises(
            ValueError, match="variable 'kinetic_energy' is recorded but"
        ) as caught:
            step_with([TAG])
    finally:
        CALCULATOR_REGISTRY[TAG] = calculator
    assert "case.output_variables declares no unit for it" in str(caught.value)


def test_a_calculator_declares_units_only_for_the_labels_it_emits(
    energy: dict[str, object],
) -> None:
    calculator = cast(type[BaseCalculator[Any]], energy["KineticEnergy"])
    stray = cast(
        type[BaseCalculator[Any]],
        type(
            "Stray",
            (calculator,),
            {"unit_dimensions": lambda self: {"somebody_else": None}},
        ),
    )
    CALCULATOR_REGISTRY[TAG] = stray
    try:
        with pytest.raises(
            ValueError, match=r"Stray declares units for \['somebody_else'\]"
        ):
            Calculator([TAG]).unit_dimensions()
    finally:
        CALCULATOR_REGISTRY[TAG] = calculator


def test_a_fresh_interpreter_holds_the_built_in_calculators_after_the_import() -> None:
    probe = (
        "import json, neurde.api.calculators as m;"
        "print(json.dumps([sorted(m.CALCULATOR_REGISTRY), sorted(m.CALCULATOR_CONFIGS.models)]))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
        check=True,
    )

    registered, configured = json.loads(result.stdout)
    assert registered == configured
    assert len(registered) == 13


def test_the_plugin_config_is_a_block_of_a_model_input_with_a_positive_scale(
    energy: dict[str, object],
) -> None:
    config = narrow(energy["KineticEnergyConfig"], type)

    block = BLOCKS.validate_python({"type": TAG, "scale": 2.0})
    default = BLOCKS.validate_python({"type": TAG})

    assert isinstance(block, config)
    assert (block.scale, default.scale) == (2.0, 0.5)
    for scale in (0.0, -1.0):
        with pytest.raises(ValidationError):
            config(scale=scale)


def test_the_decorator_refuses_a_tag_that_the_config_does_not_carry(
    energy: dict[str, object],
) -> None:
    register = cast(
        Callable[[str], Callable[[type], type]], energy["register_calculator"]
    )
    calculator = narrow(energy["KineticEnergy"], type)

    with pytest.raises(ValueError, match="registered as 'other' but its config is"):
        register("other")(calculator)

    other = type("Other", (calculator,), {})

    with pytest.raises(ValueError, match="Duplicate calculator 'kinetic_energy'"):
        register(TAG)(other)
    assert CALCULATOR_REGISTRY[TAG] is calculator


@pytest.mark.parametrize("tag", [TAG, SLOPE])
def test_a_plugin_is_in_both_registries_while_it_runs_and_gone_after(tag: str) -> None:
    assert tag not in CALCULATOR_CONFIGS.models
    assert tag not in CALCULATOR_REGISTRY

    with registered_plugin(tag):
        assert tag in CALCULATOR_CONFIGS.models
        assert tag in CALCULATOR_REGISTRY
        assert tag in sorted(CALCULATOR_CONFIGS.models)

    assert tag not in CALCULATOR_CONFIGS.models
    assert tag not in CALCULATOR_REGISTRY
    with pytest.raises(ValidationError, match="unknown calculator type"):
        BLOCKS.validate_python({"type": tag})


def test_the_slope_plugin_declares_that_it_differentiates(
    slope: dict[str, object],
) -> None:
    config = cast(Callable[[], CalculatorConfig], slope["DensitySlopeConfig"])
    calculator = narrow(slope["DensitySlope"], type)

    assert CALCULATOR_REGISTRY[SLOPE] is calculator
    assert type(config()).differentiates is True
    assert build_calculator(config()).needs_grid(set()) is True
    assert build_calculator(config()).labels() == [SLOPE]
    assert slope["host_partials"] is host_partials


def test_a_collision_filter_refuses_the_slope_plugin_as_it_has_no_grid(
    slope: dict[str, object],
) -> None:
    del slope

    with pytest.raises(ValidationError, match="takes a spatial derivative"):
        ThresholdFilterConfig.model_validate(
            {"variable": "density", "calculator": {"type": SLOPE}, "cutoff": 1.0}
        )


def test_the_slope_plugin_takes_the_central_difference_of_the_finite_volume_host(
    page: dict[str, object], slope: dict[str, object]
) -> None:
    del slope
    namespace = dict(page)
    printed = io.StringIO()
    source = compile(
        block_source("run", SLOPE),
        "api-calculators run slope",
        "exec",
        dont_inherit=True,
    )
    with contextlib.redirect_stdout(printed):
        exec(source, namespace)  # noqa: S102

    computed = cast(dict[str, torch.Tensor], namespace["slope"])[SLOPE]
    solver = finite_volume_solver(narrow(namespace["slope_solver"], BaseSolver))
    spacing = 1.0 / 16
    centers = (torch.arange(16, dtype=torch.float64) + 0.5) * spacing
    wave = 2.0 * math.pi
    exact = 0.1 * wave * torch.cos(wave * centers)
    central = 0.1 * math.sin(wave * spacing) / spacing * torch.cos(wave * centers)
    assert isinstance(solver, SpatialDerivativeHost)
    assert printed.getvalue() == (
        "(1, 1, 16) 0.0157\nSimpleNamespace has no grid to take derivatives over\n"
    )
    assert tuple(computed.shape) == (1, 1, 16)
    torch.testing.assert_close(computed[0, 0, 1:-1], central[1:-1])
    assert (computed[0, 0] - exact)[1:-1].abs().max() < 0.03 * exact.abs().max()


def test_the_slope_plugin_takes_the_lattice_stencil_of_the_lbm_host(
    slope: dict[str, object],
) -> None:
    del slope
    solver = lbm_solver(solver_for("testing/minimal_weakly"))
    n = 48
    wave = 2.0 * math.pi / n
    x = torch.arange(n, dtype=torch.float64).view(1, 1, n, 1).expand(1, 1, n, n)
    fields = Fields.build(
        catalog=None, observables={"density": 1.0 + 0.1 * torch.sin(wave * x)}
    )

    computed = Calculator([SLOPE]).compute(fields, solver)[SLOPE]

    exact = 0.1 * wave * torch.cos(wave * x)
    assert isinstance(solver, SpatialDerivativeHost)
    assert tuple(computed.shape) == (1, 1, n, n)
    assert (computed - exact).abs().max() < 0.02 * exact.abs().max()


def test_a_host_with_no_grid_refuses_to_differentiate(page: dict[str, object]) -> None:
    host = cast(Any, page["host"])

    assert not isinstance(host, SpatialDerivativeHost)
    with pytest.raises(TypeError, match="has no grid to take derivatives over"):
        host_partials(host, torch.zeros(1, 1, 4))
