# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Finding what a model is made of, through the wrap around it:

`neurde/simulation/access.py`.
"""

from __future__ import annotations

import pytest
import torch.nn as nn
from neurde.simulation.access import (
    acts_on_clock,
    checkpoints_of,
    kinetic_solver_of,
    lattice_of,
    solver_of,
)
from tests.support.cases import compose_case
from tests.support.solvers import build_solver, fresh_solver_for, surrogate_for


def test_a_solver_is_its_own_solver() -> None:
    solver, _ = build_solver(compose_case("testing/control_steady_stop"))

    assert solver_of(solver) is solver


def test_a_dict_of_components_has_no_single_solver() -> None:
    with pytest.raises(TypeError, match="no single solver"):
        solver_of(nn.ModuleDict())


def test_the_lbm_solver_keeps_the_checkpoints_a_trainer_asks_for() -> None:
    solver, _ = build_solver(compose_case("testing/control_steady_stop"))

    assert checkpoints_of(solver) is kinetic_solver_of(solver).checkpoints


def test_a_solver_that_checkpoints_no_components_says_so() -> None:
    solver, _ = build_solver(compose_case("sod/default"))

    with pytest.raises(TypeError, match="keeps no component checkpoints"):
        checkpoints_of(solver)


def test_the_lattice_of_a_solver_is_the_one_it_steps_on() -> None:
    solver, _ = build_solver(compose_case("testing/control_steady_stop"))

    assert lattice_of(solver) is kinetic_solver_of(solver).lattice


def test_a_kinetic_solver_is_itself_and_a_surrogate_is_refused() -> None:
    solver, _ = build_solver(compose_case("testing/control_steady_stop"))
    assert kinetic_solver_of(solver) is solver

    surrogate = surrogate_for("testing/minimal_compressible", model="fno")
    with pytest.raises(TypeError, match="does not step on a velocity set"):
        kinetic_solver_of(surrogate)


@pytest.mark.parametrize(
    ("case", "acts"),
    [
        pytest.param("testing/minimal_compressible", False, id="autonomous"),
        pytest.param("testing/control_steady_stop", True, id="runtime-control"),
        pytest.param("testing/minimal_random_modes", True, id="forcing-by-step"),
    ],
)
def test_a_run_acts_on_the_clock_when_its_tracks_or_its_forcing_read_it(
    case: str, acts: bool
) -> None:
    solver = fresh_solver_for(case)

    assert acts_on_clock(solver) is acts
