# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/utils/compile.py`: the one switch, cache and options of the kernels'
``torch.compile``, and the solvers' scope of it."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from neurde.config.common.discretization import resolve_discretization
from neurde.simulation.access import kinetic_solver_of
from neurde.utils.compile import (
    compile_enabled,
    compile_scope,
    compiled_method,
    fused,
    fused_cache,
    method_cache,
)
from tests.support.cases import compose_case
from tests.support.solvers import fresh_solver_for, steps_from_case_initialize
from torch._dynamo.utils import counters


def affine(x: torch.Tensor) -> torch.Tensor:
    return 2.0 * x + 1.0


class Scaler:
    def __init__(self, factor: float) -> None:
        self.factor = factor

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.factor


@pytest.fixture
def empty_fused_cache() -> Iterator[None]:
    fused_cache.clear()
    yield
    fused_cache.clear()


@pytest.fixture
def empty_method_cache() -> Iterator[None]:
    method_cache.clear()
    yield
    method_cache.clear()


def test_kernels_take_their_compiled_path_only_inside_a_scope_that_asks_for_it() -> (
    None
):
    assert not compile_enabled()
    with compile_scope(True):
        assert compile_enabled()
        with compile_scope(False):
            assert not compile_enabled()
        assert compile_enabled()
    assert not compile_enabled()


def test_the_scope_ends_with_the_block_that_raised() -> None:
    with pytest.raises(RuntimeError), compile_scope(True):
        raise RuntimeError
    assert not compile_enabled()


def test_a_kernel_is_run_as_written_outside_a_scope(empty_fused_cache: None) -> None:
    assert fused(affine) is affine
    assert not fused_cache


@pytest.mark.compile
@pytest.mark.usefixtures("empty_fused_cache")
def test_inside_a_scope_a_kernel_is_compiled_once_for_every_shape() -> None:
    with compile_scope(True):
        kernel = fused(affine)
        assert kernel is not affine
        assert fused(affine) is kernel
        graphs_before = counters["stats"]["unique_graphs"]
        for rows in (3, 50, 7):
            x = torch.linspace(0.0, 1.0, rows, dtype=torch.float64)
            torch.testing.assert_close(kernel(x), affine(x))
        assert counters["stats"]["unique_graphs"] == graphs_before + 1


@pytest.mark.compile
@pytest.mark.usefixtures("empty_fused_cache")
def test_a_kernel_first_asked_for_while_tracing_does_not_cache_the_uncompiled_one() -> (
    None
):
    """A compile met while Dynamo traces is inlined as the plain function: caching it
    would leave every later eager call uncompiled."""
    x = torch.linspace(0.0, 1.0, 5, dtype=torch.float64)
    with compile_scope(True):
        traced = torch.compile(lambda y: fused(affine)(y))
        torch.testing.assert_close(traced(x), affine(x))
        assert affine not in fused_cache

        assert fused(affine) is not affine
        assert fused(affine) is fused_cache[affine]


def test_a_family_that_compiles_a_step_scopes_it_for_the_host() -> None:
    lbm = kinetic_solver_of(fresh_solver_for("testing/minimal_compressible"))
    finite_volume = kinetic_solver_of(fresh_solver_for("sod/default"))

    for solver in (lbm, finite_volume):
        with solver.kernel_compile_scope():
            assert not compile_enabled(), "a run that does not compile is eager"
        solver.compile_active = True

    with lbm.kernel_compile_scope():
        assert compile_enabled()
    with finite_volume.kernel_compile_scope():
        assert not compile_enabled(), (
            "finite-volume solver scopes its kernels inside the step"
        )
    assert not compile_enabled()


@pytest.mark.compile
@pytest.mark.parametrize(
    "compiled", [False, pytest.param(True, marks=pytest.mark.slow)]
)
@pytest.mark.usefixtures("empty_fused_cache")
def test_a_stepped_lbm_solver_compiles_its_kernels_when_the_run_does(
    compiled: bool,
) -> None:
    case = "testing/minimal_compressible"
    run_cfg = compose_case(case)
    discretization = resolve_discretization(run_cfg.simulation.discretization)
    solver = fresh_solver_for(case)
    kinetic_solver_of(solver).compile_active = compiled

    taken = steps_from_case_initialize(solver, run_cfg, discretization, steps=2)

    assert taken == 2
    assert bool(fused_cache) == compiled


@pytest.mark.compile
@pytest.mark.usefixtures("empty_method_cache")
def test_a_method_is_compiled_once_for_its_function_and_only_when_the_path_is_on() -> (
    None
):
    """With the compiled path off the method is the method; with it on, two instances
    share one compiled function and each is called with itself."""
    x = torch.ones(4, dtype=torch.float64)
    two, three = Scaler(2.0), Scaler(3.0)

    assert compiled_method(two.apply) == two.apply
    assert not method_cache

    with compile_scope(True):
        assert torch.equal(compiled_method(two.apply)(x), 2 * x)
        compiled = method_cache[Scaler.apply]
        assert torch.equal(compiled_method(three.apply)(x), 3 * x)

    assert list(method_cache) == [Scaler.apply]
    assert method_cache[Scaler.apply] is compiled
