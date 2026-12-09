# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/lbm/subgrid/eddy/registry.py`: the registry of eddy closures.

A closure that a project registers is what a case names and what the solver builds. The
built-in names resolve to the classes they had. An unknown name is refused with the
names that are registered.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from neurde.config.components.subgrid import EddyConfig, SubgridConfig
from neurde.fields import Fields
from neurde.solver.lbm.subgrid.eddy import eddy_closure_class, get_eddy_closure
from neurde.solver.lbm.subgrid.eddy.base_eddy_closure import BaseEddyClosure
from neurde.solver.lbm.subgrid.eddy.dynamic import DynamicGradientSmagorinsky
from neurde.solver.lbm.subgrid.eddy.gradient import GradientEddyViscosity
from neurde.solver.lbm.subgrid.eddy.registry import (
    EDDY_CLOSURE_REGISTRY,
    register_eddy_closure,
)
from neurde.solver.lbm.subgrid.eddy.smagorinsky import Smagorinsky
from tests.support.cases import compose_case
from tests.support.contexts import CPU64
from tests.support.fields import nonequilibrium_carrier
from tests.support.lbm import lbm_solver
from tests.support.physics import lattice
from tests.support.solvers import fresh_solver_for

CASE = "testing/minimal_weakly"
NAME = "constant_eddy_for_test"
CONSTANT = 0.25
BLOCK = f"+case.subgrid.eddy={{type: {NAME}, constant: {CONSTANT}}}"


class ConstantEddy(BaseEddyClosure):
    """The closure of a project: it adds its constant to the time scale."""

    def forward(
        self, fields: Fields, *, dist_label: str, time_scale: torch.Tensor
    ) -> torch.Tensor:
        del fields, dist_label
        return time_scale + self.config.static_constant


@pytest.fixture
def constant_eddy() -> Iterator[None]:
    """Register the project's closure for one test and take it away after."""
    register_eddy_closure(NAME)(ConstantEddy)
    yield
    del EDDY_CLOSURE_REGISTRY[NAME]


@pytest.mark.usefixtures("constant_eddy")
def test_a_closure_that_a_project_registers_is_what_a_case_names() -> None:
    subgrid = SubgridConfig.model_validate(
        {"eddy": {"type": NAME, "constant": CONSTANT}}
    )

    assert subgrid.eddy is not None
    assert subgrid.eddy.type == NAME
    assert subgrid.eddy.constant == CONSTANT
    assert f'"type":"{NAME}"' in subgrid.model_dump_json()


@pytest.mark.usefixtures("constant_eddy")
def test_a_closure_that_a_project_registers_is_what_the_solver_builds() -> None:
    solver = fresh_solver_for(CASE, BLOCK)

    closure = lbm_solver(solver).subgrid.eddy

    assert isinstance(closure, ConstantEddy)


@pytest.mark.usefixtures("constant_eddy")
def test_a_closure_that_a_project_registers_adds_to_the_time_scale() -> None:
    closure = get_eddy_closure(
        EddyConfig(type=NAME, constant=CONSTANT), CPU64, lattice("D2Q9")
    )
    time_scale = torch.full((1, 1, 4, 4), 0.8, dtype=torch.float64)

    settled = closure(
        nonequilibrium_carrier((4, 4)), dist_label="F", time_scale=time_scale
    )

    torch.testing.assert_close(settled, time_scale + CONSTANT)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("smagorinsky", Smagorinsky),
        ("wale", GradientEddyViscosity),
        ("vreman", GradientEddyViscosity),
        ("sigma", GradientEddyViscosity),
        ("dynamic_gradient_smagorinsky", DynamicGradientSmagorinsky),
    ],
)
def test_a_built_in_name_resolves_to_the_class_it_had(
    name: str, expected: type[BaseEddyClosure]
) -> None:
    assert eddy_closure_class(name) is expected


def test_an_unregistered_name_is_refused_with_the_registered_names() -> None:
    with pytest.raises(ValueError, match="no_such_closure") as refused:
        get_eddy_closure(
            EddyConfig(type="no_such_closure", constant=0.1), CPU64, lattice("D2Q9")
        )

    for name in ("smagorinsky", "wale", "vreman", "sigma"):
        assert name in str(refused.value)


def test_compose_refuses_a_case_that_names_an_unregistered_closure() -> None:
    with pytest.raises(ValueError, match="registered ones are"):
        compose_case(
            CASE, ["+case.subgrid.eddy={type: no_such_closure, constant: 0.1}"]
        )


def test_a_name_registers_one_class_only() -> None:
    class Other(BaseEddyClosure):
        pass

    with pytest.raises(ValueError, match="smagorinsky"):
        register_eddy_closure("smagorinsky")(Other)


def test_a_class_registers_twice_under_one_name() -> None:
    assert register_eddy_closure("smagorinsky")(Smagorinsky) is Smagorinsky


def test_only_an_eddy_closure_registers() -> None:
    class NotAClosure:
        pass

    with pytest.raises(TypeError, match="NotAClosure"):
        register_eddy_closure("not_a_closure_for_test")(NotAClosure)  # ty: ignore[invalid-argument-type]
    assert "not_a_closure_for_test" not in EDDY_CLOSURE_REGISTRY
