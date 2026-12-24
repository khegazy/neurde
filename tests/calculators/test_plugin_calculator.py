# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""A calculator that a project registers is what a case names, as a built-in one is."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Literal, override

import pytest
import torch
from neurde.calculators import Calculator
from neurde.calculators.base import (
    CalculatorContext,
    Input,
    Kind,
    SingleFieldCalculator,
)
from neurde.calculators.registry import (
    CALCULATOR_REGISTRY,
    build_calculator,
    default_config,
    register_calculator,
)
from neurde.config.collisions.entropic.learned.mlp import EntropicMLPCollision
from neurde.config.components.calculators import (
    CALCULATOR_CONFIGS,
    CalculatorConfig,
    DistRef,
    NeqConfig,
)
from neurde.fields import Fields
from neurde.units.dimension import UnitDimension
from neurde.units.quantities import DENSITY
from pydantic import BaseModel, ValidationError
from tests.support.assertions import present
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.contexts import case_context
from tests.support.solvers import (
    fresh_solver_for,
    rollout_from_observables,
    solver_for,
)

TAG = "scaled_density_for_test"
UNITED = "united_density_for_test"


class ScaledDensityConfig(CalculatorConfig):
    """The block of a calculator that a project adds: the density times a constant."""

    type: Literal["scaled_density_for_test"] = "scaled_density_for_test"
    factor: float
    variations: list[Literal["abs"]] = []


class ScaledDensity(SingleFieldCalculator[ScaledDensityConfig]):
    Config = ScaledDensityConfig
    kind = Kind.SCALAR

    @override
    def requires(self) -> tuple[Input, ...]:
        return (Input("observables", "density"),)

    @override
    def evaluate(self, fields: Fields, solver: CalculatorContext) -> torch.Tensor:
        del solver
        return self.config.factor * fields.observables["density"]


class UnitedDensityConfig(CalculatorConfig):
    """The block of a plugin calculator that declares the unit of its outputs."""

    type: Literal["united_density_for_test"] = "united_density_for_test"
    variations: list[Literal["abs"]] = []


class UnitedDensity(SingleFieldCalculator[UnitedDensityConfig]):
    """The density, which the unit table of a run does not list under this label."""

    Config = UnitedDensityConfig
    kind = Kind.SCALAR

    @override
    def requires(self) -> tuple[Input, ...]:
        return (Input("observables", "density"),)

    @override
    def evaluate(self, fields: Fields, solver: CalculatorContext) -> torch.Tensor:
        del solver
        return fields.observables["density"]

    @override
    def unit_dimensions(self) -> dict[str, UnitDimension | None]:
        return dict.fromkeys(self.labels(), DENSITY)


class StrayUnit(UnitedDensity):
    """A calculator that declares a unit for a label that it does not emit."""

    @override
    def unit_dimensions(self) -> dict[str, UnitDimension | None]:
        return {"somebody_else": None}


class Refs(BaseModel):
    """A block that holds calculator references, as an ``input_dists`` list does."""

    refs: list[DistRef]


@pytest.fixture
def scaled_density() -> Iterator[None]:
    """Register the project's calculator for one test and take it away after."""
    CALCULATOR_CONFIGS.register(ScaledDensityConfig)
    register_calculator(TAG)(ScaledDensity)
    yield
    del CALCULATOR_CONFIGS.models[TAG]
    del CALCULATOR_REGISTRY[TAG]


@pytest.mark.usefixtures("scaled_density")
def test_a_calculator_that_a_project_registers_is_what_a_case_names() -> None:
    block = EntropicMLPCollision.model_validate(
        {
            "type": "entropic",
            "method": "mlp",
            "layer_widths": [-1, 1],
            "input_observables": [{"type": TAG, "factor": 3.0}],
        }
    )

    assert isinstance(block.input_observables, list)
    (function,) = block.input_observables
    assert isinstance(function, ScaledDensityConfig)
    assert function.factor == 3.0
    assert '"factor":3.0' in block.model_dump_json()


@pytest.mark.usefixtures("scaled_density")
def test_a_string_stays_a_population_name_and_a_mapping_is_a_calculator() -> None:
    refs = Refs.model_validate(
        {"refs": ["F", "neq", {"type": TAG, "factor": 2.0}, {"type": "neq"}]}
    )

    plain, tag, plugin, built_in = refs.refs
    assert (plain, tag) == ("F", "neq")
    assert isinstance(plugin, ScaledDensityConfig)
    assert isinstance(built_in, NeqConfig)


@pytest.mark.usefixtures("scaled_density")
def test_a_calculator_that_a_project_registers_computes_its_field() -> None:
    solver = solver_for("testing/minimal")
    density = torch.rand(1, 1, 4, 4)
    fields = Fields.build(catalog=None, observables={"density": density})
    config = ScaledDensityConfig(factor=3.0, variations=["abs"])

    calculator = Calculator([config])

    assert calculator.labels() == [f"{TAG}_abs"]
    out = calculator.compute(fields, solver)
    torch.testing.assert_close(out[f"{TAG}_abs"], (3.0 * density).abs())


def test_a_calculator_block_names_its_type_and_an_unknown_one_is_refused() -> None:
    with pytest.raises(ValidationError, match="names its 'type'"):
        Refs.model_validate({"refs": [{"calculator": "neq"}]})
    with pytest.raises(ValidationError, match="unknown calculator type 'nope'"):
        Refs.model_validate({"refs": [{"type": "nope"}]})


@pytest.fixture
def united_density() -> Iterator[None]:
    """Register the calculator that declares its unit for one test."""
    CALCULATOR_CONFIGS.register(UnitedDensityConfig)
    register_calculator(UNITED)(UnitedDensity)
    yield
    del CALCULATOR_CONFIGS.models[UNITED]
    del CALCULATOR_REGISTRY[UNITED]


@pytest.mark.usefixtures("united_density")
def test_a_calculator_that_declares_its_unit_is_recorded_by_a_run() -> None:
    """Without the declaration the run refuses the label when it seals its table."""
    solver = fresh_solver_for(
        "testing/minimal", f"++case.physics.output_variables=[{UNITED}]"
    )
    density = torch.full((1, 1, 48, 48), 1.5, dtype=torch.float64)
    velocity = torch.zeros((1, 2, 48, 48), dtype=torch.float64)
    temperature = torch.full_like(density, 1.0 / 3.0)

    recorded = rollout_from_observables(
        solver,
        {"density": density, "velocity": velocity, "temperature": temperature},
        steps=2,
        record_observables=[UNITED, "density"],
    )

    assert recorded[UNITED].shape == recorded["density"].shape
    torch.testing.assert_close(recorded[UNITED], recorded["density"])


@pytest.mark.usefixtures("united_density")
def test_the_unit_a_calculator_declares_converts_with_the_frame_of_the_run() -> None:
    calculator = Calculator([UnitedDensityConfig(variations=["abs"])])
    context = case_context(compose_case("testing/minimal", UNIT_VARIANTS["SI_scaled"]))

    specs = calculator.variables(2, context.units)
    context.declare(specs, calculator.unit_dimensions())
    context.seal()

    (spec,) = specs
    assert (spec.name, spec.frame_policy) == (f"{UNITED}_abs", "convert")
    assert present(context.units[spec.name].factor) == present(
        context.units["density"].factor
    )


@pytest.mark.usefixtures("united_density")
def test_a_calculator_declares_units_only_for_labels_it_emits() -> None:
    CALCULATOR_REGISTRY[UNITED] = StrayUnit
    try:
        calculator = Calculator([UnitedDensityConfig()])
        with pytest.raises(
            ValueError, match=r"StrayUnit declares units for \['somebody_else'\]"
        ):
            calculator.unit_dimensions()
    finally:
        CALCULATOR_REGISTRY[UNITED] = UnitedDensity


def test_the_built_in_calculators_declare_no_unit_of_their_own() -> None:
    labels = [
        "vorticity",
        "dilatation",
        "mach",
        "neq",
        "hellinger",
        "h_function",
    ]

    assert Calculator(labels).unit_dimensions() == {}


def test_a_tag_that_no_calculator_registers_is_refused_with_the_registered_tags() -> (
    None
):
    config = NeqConfig(type="neq")
    unknown = config.model_copy(update={"type": "no_such_calculator"})

    with pytest.raises(KeyError, match="no_such_calculator.*registered ones are"):
        build_calculator(unknown)
    with pytest.raises(KeyError, match="no_such_calculator.*registered ones are"):
        default_config("no_such_calculator")
