# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The map of the main loop in `docs/kinetic-theory/solver-and-run.qmd` is true.

Every symbol the "Where is the main loop?" table names resolves, and the calls it
describes are made: the loop advances the solver, `advance` takes its `step`, and a
solver's step takes trials. A rename that breaks the table fails here, not in a
reader's search.
"""

from __future__ import annotations

import importlib
import inspect
import re

import pytest
from neurde.solver.base.kinetic_solver import KineticSolver
from neurde.solver.base.solver import BaseSolver
from tests.contracts.suite_scan import REPO_ROOT

PAGE = REPO_ROOT / "docs" / "kinetic-theory" / "solver-and-run.qmd"
SYMBOL = re.compile(r"`(neurde(?:\.\w+)+)`")


def map_section() -> str:
    text = PAGE.read_text()
    start = text.index("## Where is the main loop?")
    return text[start : text.index("\n## ", start + 1)]


def resolve(dotted: str) -> object:
    """The object *dotted* names: the longest importable module, then attributes."""
    parts = dotted.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            found: object = importlib.import_module(".".join(parts[:cut]))
        except ModuleNotFoundError:
            continue
        for name in parts[cut:]:
            found = getattr(found, name)
        return found
    raise ModuleNotFoundError(dotted)


SYMBOLS = sorted(set(SYMBOL.findall(map_section())))


def test_the_map_names_the_whole_path() -> None:
    assert len(SYMBOLS) >= 12, SYMBOLS
    assert "neurde.solver.base.solver.BaseSolver.forward" in SYMBOLS


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_every_symbol_of_the_map_resolves(symbol: str) -> None:
    assert resolve(symbol) is not None


def test_the_loop_advances_the_solver() -> None:
    assert "self.advance(" in inspect.getsource(BaseSolver.forward)


def test_the_solver_takes_its_step_inside_the_unit_bracket() -> None:
    body = inspect.getsource(BaseSolver.advance)
    assert "self.step(" in body
    assert "self.normalize_units_data(" in body


def test_a_kinetic_solvers_step_takes_trials_until_one_is_accepted() -> None:
    assert "self.trial(" in inspect.getsource(BaseSolver.step)
    assert "self.step_policy.judge(" in inspect.getsource(KineticSolver.trial)


def test_the_solver_runs_the_loop_inside_the_families_session() -> None:
    body = inspect.getsource(BaseSolver.forward)
    assert "self.rollout_entry.session(" in body
    assert "while should_continue_rollout(" in body


def test_an_entry_yields_to_the_loop_between_its_setup_and_its_close() -> None:
    from neurde.solver.base.rollout import KineticRollout
    from neurde.solver.surrogate.rollout import SurrogateRollout

    for entry in (KineticRollout.session, SurrogateRollout.session):
        assert "yield session, fields" in inspect.getsource(entry), entry.__qualname__
