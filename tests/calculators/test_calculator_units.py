# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The reductions of the dimensional calculators convert with the field they reduce.

``vorticity`` and ``dilatation`` are rates, and ``momentum_flux_tensor`` is a pressure.
A reduction of one (``abs``, ``L1``, ``L2``) has that dimension, so a case in physical
units records it in physical units. The test declares the outputs of a calculator in
the context of a scaled SI case, as the solver does, and seals it.
"""

from __future__ import annotations

import typing

import pytest
import torch
from neurde.calculators import Calculator
from neurde.calculators.base import SingleFieldCalculator
from neurde.calculators.registry import CALCULATOR_REGISTRY, default_config
from neurde.config.components.calculators import (
    AnyCalculatorConfig,
    CurrentDensityConfig,
    DepartureMomentsConfig,
    DilatationConfig,
    MagneticFieldGradientsConfig,
    MatrixReduction,
    MomentumFluxTensorConfig,
    PermeabilityConfig,
    PorosityGradientConfig,
    Reduction,
    VorticityConfig,
)
from neurde.normalization.units_norm import convert_mapping
from pydantic import TypeAdapter
from tests.support.assertions import narrow, present
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.contexts import case_context

_CALCULATORS = TypeAdapter(AnyCalculatorConfig)

N = 6
D = 2
REDUCTIONS: list[Reduction] = ["abs", "L1", "L2"]
FLUX_REDUCTIONS: list[MatrixReduction] = [*REDUCTIONS, "trace", "deviatoric"]
FIELDS = {
    "vorticity": (VorticityConfig, (2, 1, N, N)),
    "dilatation": (DilatationConfig, (2, 1, N, N)),
    "momentum_flux_tensor": (MomentumFluxTensorConfig, (2, D, D, N, N)),
}


@pytest.mark.parametrize("name", list(FIELDS))
def test_a_reduction_of_a_dimensional_calculator_has_the_value_of_the_converted_field(
    name: str,
) -> None:
    config, shape = FIELDS[name]
    calculator = Calculator([config(variations=REDUCTIONS)])
    context = case_context(compose_case("testing/minimal", UNIT_VARIANTS["SI_scaled"]))
    context.declare(calculator.variables(D, context.units))
    context.seal()
    units = context.units
    lattice = torch.randn(*shape, dtype=torch.float64)
    single = narrow(calculator.calculators[0], SingleFieldCalculator)
    reductions = single.derive(lattice)

    physical = convert_mapping(reductions, units, inverse=True)

    factor = present(units[name].factor)
    assert factor != 1.0
    expected = single.derive(lattice * factor)
    assert set(physical) == {f"{name}_{reduction}" for reduction in REDUCTIONS}
    for label, value in physical.items():
        assert present(units[label].factor) == factor, label
        torch.testing.assert_close(value, expected[label], rtol=1e-12, atol=0.0)


def test_every_reduction_of_the_dimensional_calculators_converts() -> None:
    calculator = Calculator(
        [
            VorticityConfig(variations=REDUCTIONS),
            DilatationConfig(variations=REDUCTIONS),
            MomentumFluxTensorConfig(variations=FLUX_REDUCTIONS),
        ]
    )

    units = case_context(compose_case("testing/minimal")).units

    policy = {spec.name: spec.frame_policy for spec in calculator.variables(D, units)}

    assert set(policy) == {
        f"{name}_{reduction}"
        for name in ("vorticity", "dilatation", "momentum_flux_tensor")
        for reduction in REDUCTIONS
    } | {"momentum_flux_tensor_trace", "momentum_flux_tensor_deviatoric"}
    assert set(policy.values()) == {"convert"}


def test_a_dimensional_output_the_physics_owns_converts_with_its_declared_dimension() -> (
    None
):
    """The ``current`` and the divergence of ``B`` are in the unit table of an MHD run and
    not in the core table: they convert, and the unit table has a factor for each."""
    calculator = Calculator([MagneticFieldGradientsConfig()])
    context = case_context(
        compose_case("testing/minimal_mhd", UNIT_VARIANTS["SI_scaled"])
    )

    specs = {spec.name: spec for spec in calculator.variables(D, context.units)}
    context.declare(specs.values())
    context.seal()

    assert {name: spec.frame_policy for name, spec in specs.items()} == {
        "current": "convert",
        "divergence_b": "convert",
    }
    for name in specs:
        assert present(context.units[name].factor) != 1.0


def test_a_current_asked_alone_converts_in_an_mhd_run() -> None:
    context = case_context(compose_case("testing/minimal_mhd"))

    (spec,) = Calculator([CurrentDensityConfig()]).variables(D, context.units)

    assert (spec.name, spec.frame_policy) == ("current", "convert")


def test_a_reduction_of_the_current_converts_with_the_current() -> None:
    calculator = Calculator([CurrentDensityConfig(variations=REDUCTIONS)])
    context = case_context(
        compose_case("testing/minimal_mhd", UNIT_VARIANTS["SI_scaled"])
    )

    specs = calculator.variables(D, context.units)
    context.declare(specs)
    context.seal()

    assert {spec.name: spec.frame_policy for spec in specs} == {
        f"current_{reduction}": "convert" for reduction in REDUCTIONS
    }
    factor = present(context.units["current"].factor)
    assert factor != 1.0
    for spec in specs:
        assert present(context.units[spec.name].factor) == factor


def test_the_same_output_is_a_pure_number_where_no_physics_declares_it() -> None:
    """A physics with no magnetic field leaves ``current`` out of the unit table."""
    context = case_context(compose_case("testing/minimal"))

    (spec,) = Calculator([CurrentDensityConfig()]).variables(D, context.units)

    assert (spec.name, spec.frame_policy) == ("current", "passthrough")


def every_output(tag: str) -> AnyCalculatorConfig:
    """The config of the calculator *tag* that asks for every output it can emit."""
    field = type(default_config(tag)).model_fields.get("variations")
    block: dict[str, object] = {"type": tag}
    if field is not None:
        (alias,) = typing.get_args(field.annotation)
        block["variations"] = list(typing.get_args(getattr(alias, "__value__", alias)))
    return _CALCULATORS.validate_python(block)


@pytest.mark.parametrize("tag", sorted(CALCULATOR_REGISTRY))
def test_every_output_of_every_calculator_is_recorded_without_failing_the_seal(
    tag: str,
) -> None:
    """A recorded output with no unit entry fails the seal."""
    context = case_context(compose_case("testing/minimal_compressible_mhd"))
    calculator = Calculator([every_output(tag)])

    context.declare(calculator.variables(D, context.units))
    context.seal()

    assert all(context.units.get(label) is not None for label in calculator.labels())


def test_the_size_of_a_porosity_gradient_converts_as_one_over_a_length() -> None:
    calculator = Calculator([PorosityGradientConfig(variations=REDUCTIONS)])
    context = case_context(compose_case("testing/minimal", UNIT_VARIANTS["SI_scaled"]))

    specs = calculator.variables(D, context.units)
    context.declare(specs)
    context.seal()

    assert {spec.frame_policy for spec in specs} == {"convert"}
    for spec in specs:
        entry = context.units[spec.name]
        assert present(entry.factor) == pytest.approx(
            1.0 / context.units.conversion.C_x
        )


@pytest.mark.parametrize(
    "config",
    [PermeabilityConfig(), DepartureMomentsConfig()],
    ids=["permeability", "departure_moments"],
)
def test_a_ratio_calculator_records_a_pure_number_that_does_not_convert(
    config: AnyCalculatorConfig,
) -> None:
    """Both are ratios of like quantities, so a unit system leaves them alone."""
    context = case_context(compose_case("testing/minimal", UNIT_VARIANTS["SI_scaled"]))

    specs = Calculator([config]).variables(D, context.units)
    context.declare(specs)
    context.seal()

    assert {spec.frame_policy for spec in specs} == {"passthrough"}
    assert all(context.units[spec.name].dimension is None for spec in specs)
