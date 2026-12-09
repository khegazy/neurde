# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The LBM ``torch.compile`` layout (`neurde.solver.lbm.compile_layout`) on real
solvers: an iterative (Levermore) equilibrium keeps its Newton solve out of
the compiled region, every other solver compiles the whole step."""

from __future__ import annotations

import logging

import pytest
from neurde.logging.log_tags import LogTag
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base.compile_layout import log_compile_layout
from neurde.solver.lbm.compile_layout import (
    eager_solver_step,
    iterative_equilibrium_on_solver,
)
from tests.support.lbm import lbm_solver
from tests.support.solvers import fresh_solver_for, solver_for

ITERATIVE = "testing/minimal_compressible"
CLOSED_FORM = "testing/minimal_weakly"


@pytest.mark.parametrize(
    ("case", "iterative"),
    [
        pytest.param(ITERATIVE, True, id="levermore-g"),
        pytest.param(CLOSED_FORM, False, id="entropic-f-only"),
    ],
)
def test_iterative_equilibrium_is_detected_from_the_equilibria_classes(
    case: str, iterative: bool
) -> None:
    """Detection is by class, since the factory strips ``type`` from the model
    config."""
    solver = lbm_solver(solver_for(case))

    assert iterative_equilibrium_on_solver(solver) is iterative


@pytest.mark.compile
def test_an_iterative_equilibrium_compiles_the_collide_advect_split_only() -> None:
    solver = kinetic_solver_of(fresh_solver_for(ITERATIVE))

    layout = solver.compile_core()

    assert layout.arm == "iterative_equilibrium"
    assert layout.compiled == ["single_step_collide_advect"]


@pytest.mark.compile
def test_a_closed_form_equilibrium_compiles_the_full_step() -> None:
    solver = kinetic_solver_of(fresh_solver_for(CLOSED_FORM))

    layout = solver.compile_core()

    assert layout.arm == "full_step"
    assert layout.compiled == ["step"]


@pytest.mark.compile
def test_the_compile_layout_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    solver = kinetic_solver_of(fresh_solver_for(ITERATIVE))
    solver.compile_layout = solver.compile_core()

    with caplog.at_level(logging.INFO, logger="neurde.simulation"):
        log_compile_layout(solver)

    assert any(
        str(LogTag.NEURDE_COMPILE) in record.message for record in caplog.records
    )


@pytest.mark.compile
def test_compiling_twice_compiles_the_eager_step_again_not_the_compiled() -> None:
    solver = kinetic_solver_of(fresh_solver_for(CLOSED_FORM))

    solver.compile_core()
    solver.compile_core()

    with eager_solver_step(solver):
        assert solver.step.__func__ is type(solver).step
