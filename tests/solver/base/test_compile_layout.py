# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/base/compile_layout.py`: which kernels a finite-volume solver compiles.

A finite-volume solver compiles its cached transform kernels selectively; the step itself, the
trial and the time-stepping policy stay eager. The layout records that choice, and both
entry points that select it (`apply_model_compile`, `compile_solver_step_kernel`) agree.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import pytest
from neurde.logging.log_tags import LogTag
from neurde.solver.base import BaseSolver
from neurde.solver.base.compile_layout import (
    CompileArm,
    CompileLayout,
    log_compile_layout,
)
from neurde.solver.compile import (
    apply_model_compile,
    compile_solver_step_kernel,
)
from tests.support import fresh_solver_for
from tests.support.finite_volume_solver import finite_volume_solver

SOD_16 = ("sod/default", "case.discretization.spatial.grid=[16]")


def test_finite_volume_solver_compiles_its_transform_kernels_and_nothing_before_it_is_asked() -> (
    None
):
    solver = finite_volume_solver(fresh_solver_for(*SOD_16))

    assert solver.compile_core().arm == "finite_volume_kernels"
    assert not solver.compile_active


def _select(solver: BaseSolver) -> None:
    assert compile_solver_step_kernel(solver) is True


@pytest.mark.parametrize(
    "entry", [apply_model_compile, _select], ids=("apply_model_compile", "step_kernel")
)
def test_compile_entry_points_select_the_finite_volume_kernels_without_wrapping_the_step(
    entry: Callable[[BaseSolver], None],
) -> None:
    solver = fresh_solver_for(*SOD_16)
    entry(solver)

    layout = finite_volume_solver(solver).compile_layout
    assert layout is not None
    assert layout.arm == "finite_volume_kernels"
    assert layout.compiled == ["transform_kernels"]


def test_apply_model_compile_marks_the_solver_compile_active() -> None:
    solver = fresh_solver_for(*SOD_16)
    apply_model_compile(solver)
    assert finite_volume_solver(solver).compile_active


def test_the_package_root_is_the_version_and_the_model_factories() -> None:
    """Compiling a built model lives with the solvers: the root imports no torch."""
    import neurde

    assert neurde.__all__ == ["__version__", "build_solver", "get_model"]


@pytest.mark.compile
def test_a_compiled_learned_equilibrium_keeps_its_eager_method_for_amp() -> None:
    """
    Compiling replaces ``method`` with a wrapper and stashes the eager module beside it.

    The stash used to be shadowed by a class-level ``None`` default, so it was never
    made, compiling raised, and AMP would have cast the wrapper rather than the net.
    """
    from tests.support.solvers import learned_closure_for

    model = learned_closure_for("testing/minimal", population="F")
    eager = model.method
    assert model.eager_method is eager

    apply_model_compile(model)

    assert model.method is not eager
    assert model.eager_method is eager


@pytest.mark.parametrize(
    "arm",
    [
        "finite_volume_kernels",
        "iterative_equilibrium",
        "full_step",
        "learned_equilibrium",
    ],
)
def test_a_layout_is_logged_under_the_name_of_its_arm(
    arm: CompileArm, caplog: pytest.LogCaptureFixture
) -> None:
    solver = finite_volume_solver(fresh_solver_for(*SOD_16))
    solver.compile_layout = CompileLayout(arm=arm, compiled=["k"])

    with caplog.at_level(logging.INFO, logger="neurde.simulation"):
        log_compile_layout(solver)

    (record,) = caplog.records
    assert str(LogTag.NEURDE_COMPILE) in record.message
    assert arm in record.message and "['k']" in record.message


def test_a_learned_stabilizer_with_nothing_to_compile_says_it_stays_eager(
    caplog: pytest.LogCaptureFixture,
) -> None:
    solver = finite_volume_solver(fresh_solver_for(*SOD_16))
    solver.compile_layout = CompileLayout(arm="learned_stabilizer")

    with caplog.at_level(logging.INFO, logger="neurde.simulation"):
        log_compile_layout(solver)

    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert "stays eager" in record.message
