# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What one cell of the LBM conformance matrix does: rolls out, or fails, and when.

`observe` builds a cell's solver and rolls it out from the case's own initializer. Above
all it says *when* a component that does not work fails:

========== ==============================================================================
steps      built, rolled out, every observable finite
refused    the composed config or the solver build rejected it with a message
crashed    the build died on an error with no message (a bare ``KeyError``)
late       the first steps raised: the component found out only when it ran
nonfinite  rolled out and produced a non-finite observable
silent     rolled out and equals its *control* (the same cell without the component):
           the component did nothing
========== ==============================================================================

A component that cannot run with a physics is *refused*; every other outcome but ``steps``
is a defect of the component or of the declaration it lacks
(`docs/notes/research/lbm_conformance_matrix.md`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Literal

import torch
from tests.support.cases import compose_case
from tests.support.conformance_cells import GRID, PHYSICS, Cell, Overrides
from tests.support.solvers import build_solver, rollout_from_case_initialize

type Kind = Literal["steps", "refused", "crashed", "late", "nonfinite", "silent"]
type Observables = dict[str, torch.Tensor]

REACHED: dict[Kind, int] = {"late": 0, "nonfinite": 0, "crashed": 1, "refused": 2}
"""How far a failing variant got, the furthest first."""

MIN_REFUSAL_LENGTH = 20
"""A shorter message ('density') says what was missing, not what to do."""


@dataclass(frozen=True, slots=True)
class Outcome:
    kind: Kind
    message: str = ""


def _roll(case: str, overrides: Overrides, steps: int) -> tuple[Outcome, Observables]:
    """The outcome of *overrides* on *case*, and what it recorded (empty when it did not
    roll out)."""
    stage = "refused"
    try:
        run_cfg = compose_case(case, [GRID, *overrides])
        solver, discretization = build_solver(run_cfg)
        stage = "late"
        _, observables = rollout_from_case_initialize(
            solver, run_cfg, discretization, steps=steps
        )
    except Exception as error:
        message = (str(error).strip().splitlines() or [""])[0][:200]
        if stage == "refused" and len(message) < MIN_REFUSAL_LENGTH:
            return Outcome("crashed", f"{type(error).__name__}: {message}"), {}
        return Outcome(stage, f"{type(error).__name__}: {message}"), {}
    finite = all(torch.isfinite(value).all().item() for value in observables.values())
    return Outcome("steps" if finite else "nonfinite"), observables


@cache
def _control(case: str, overrides: Overrides, steps: int) -> Observables:
    outcome, observables = _roll(case, overrides, steps)
    return observables if outcome.kind == "steps" else {}


def _same(observed: Observables, control: Observables) -> bool:
    return (
        bool(control)
        and observed.keys() == control.keys()
        and all(torch.equal(observed[name], control[name]) for name in observed)
    )


def observe(cell: Cell) -> Outcome:
    """What *cell* does: the outcome of its first variant that rolls out, else the one
    of its variants that got furthest (a partner a physics refuses says less than a face
    that failed while stepping)."""
    case = PHYSICS[cell.physics].case
    failed: list[Outcome] = []
    for variant in cell.variants:
        outcome, observables = _roll(case, variant.overrides, cell.steps)
        if outcome.kind != "steps":
            failed.append(outcome)
            continue
        control = variant.control
        if control is not None and _same(
            observables, _control(case, control, cell.steps)
        ):
            return Outcome("silent", "equals the same run without it")
        return outcome
    return min(failed, key=lambda outcome: REACHED[outcome.kind])
