# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/subgrid/eddy.py`: the registry of gradient operators.

A function that a project registers is what a case names as an eddy closure, on the
lattice and in the finite-volume step. The built-in operators keep their names and their
dimensions. An unknown name is refused with the names that are registered.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from neurde.config.components.subgrid import EddyConfig
from neurde.solver.lbm.subgrid.eddy import eddy_closure_class, get_eddy_closure
from neurde.solver.lbm.subgrid.eddy.gradient import GradientEddyViscosity
from neurde.solver.lbm.subgrid.eddy.registry import EDDY_CLOSURE_REGISTRY
from neurde.subgrid.eddy import (
    GRADIENT_OPERATORS,
    eddy_viscosity_of,
    gradient_operator,
    register_gradient_operator,
    require_dimension,
    sigma_operator,
    vreman_operator,
    wale_operator,
)
from tests.support.contexts import CPU64
from tests.support.physics import lattice

NAME = "unit_frequency_for_test"
CONSTANT = 0.5


def unit_frequency(gradient: torch.Tensor, numeric: object) -> torch.Tensor:
    """The operator of a project: ``D = 1`` everywhere."""
    del numeric
    return torch.ones_like(gradient[:, :1, 0])


@pytest.fixture
def unit_operator() -> Iterator[None]:
    """Register the project's operator for one test and take it away after."""
    register_gradient_operator(NAME, dimensions={2})(unit_frequency)
    yield
    del GRADIENT_OPERATORS[NAME]
    EDDY_CLOSURE_REGISTRY.pop(NAME, None)


def test_the_built_in_operators_keep_their_names_and_dimensions() -> None:
    assert {
        name: GRADIENT_OPERATORS[name].frequency for name in GRADIENT_OPERATORS
    } == {
        "wale": wale_operator,
        "vreman": vreman_operator,
        "sigma": sigma_operator,
    }
    assert GRADIENT_OPERATORS["wale"].dimensions is None
    assert GRADIENT_OPERATORS["vreman"].dimensions is None
    assert GRADIENT_OPERATORS["sigma"].dimensions == frozenset({3})


@pytest.mark.usefixtures("unit_operator")
def test_an_operator_that_a_project_registers_is_found_with_its_dimensions() -> None:
    found = gradient_operator(NAME)

    assert found.frequency is unit_frequency
    assert found.dimensions == frozenset({2})


@pytest.mark.usefixtures("unit_operator")
def test_an_operator_is_refused_in_a_dimension_it_does_not_support() -> None:
    require_dimension(NAME, 2)
    with pytest.raises(ValueError, match=r"zero for any flow in 3 dimensions.*\[2\]"):
        require_dimension(NAME, 3)


@pytest.mark.usefixtures("unit_operator")
def test_an_operator_that_a_project_registers_gives_the_viscosity_of_its_case() -> None:
    velocity = torch.zeros(1, 2, 4, 4, dtype=torch.float64)

    viscosity = eddy_viscosity_of(
        EddyConfig(type=NAME, constant=CONSTANT), velocity, (2.0, 2.0), CPU64
    )

    # (C dx)^2 D with D = 1 and the filter width 2
    torch.testing.assert_close(viscosity, torch.full_like(viscosity, 1.0))


@pytest.mark.usefixtures("unit_operator")
def test_an_operator_that_a_project_registers_is_a_closure_of_the_lattice() -> None:
    config = EddyConfig(type=NAME, constant=CONSTANT)

    closure = get_eddy_closure(config, CPU64, lattice("D2Q9"))

    assert isinstance(closure, GradientEddyViscosity)
    assert eddy_closure_class(NAME) is GradientEddyViscosity
    with pytest.raises(ValueError, match="needs one in"):
        get_eddy_closure(config, CPU64, lattice("D3Q27"))


def test_a_function_registers_twice_under_one_name_with_one_set_of_dimensions() -> None:
    assert register_gradient_operator("wale")(wale_operator) is wale_operator


def test_a_name_registers_one_operator_only() -> None:
    with pytest.raises(ValueError, match="wale"):
        register_gradient_operator("wale")(vreman_operator)
    with pytest.raises(ValueError, match="wale"):
        register_gradient_operator("wale", dimensions={2})(wale_operator)
    assert GRADIENT_OPERATORS["wale"].frequency is wale_operator
    assert GRADIENT_OPERATORS["wale"].dimensions is None


def test_an_unknown_operator_is_refused_with_the_registered_names() -> None:
    with pytest.raises(ValueError, match="no_such_operator") as refused:
        gradient_operator("no_such_operator")

    for name in ("wale", "vreman", "sigma"):
        assert name in str(refused.value)
