# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A component declares every variable it reads that some physics does not record.

`ReadsVariables.reads` is what keeps a run from being accepted and then failing on the
first step. It only does that if it is complete, so each cell the conformance matrix rolls
out for a closure, a collision or a stabilizer (and the physics' own case) is stepped
with the carrier's reads recorded, and every observable or scratch variable a component
read must be one that every physics records, one the component declares itself, or one it
lists in `reads`.
"""

from __future__ import annotations

import pytest
from neurde.fields.carrier import PartitionView
from neurde.fields.variables.catalog import VariableCatalog
from tests.contracts.test_lbm_conformance import STEPS
from tests.support.cases import compose_case
from tests.support.conformance_cells import GRID, PHYSICS, Cell, all_cells
from tests.support.reads_audit import recording_reads
from tests.support.solvers import build_solver, rollout_from_case_initialize

AUDITED = ("observables", "mesoscopic")
AXES = ("equilibrium", "collision", "stabilizer")


def _catalog(case: str, overrides: tuple[str, ...] = ()) -> VariableCatalog:
    solver, _ = build_solver(compose_case(case, [GRID, *overrides]))
    return solver.context.variables.catalog


def _universal() -> frozenset[str]:
    """What every physics records, whatever the partition: the names a component may
    read without saying so."""
    each = [set(_catalog(physics.case).names()) for physics in PHYSICS.values()]
    return frozenset(set.intersection(*each))


UNIVERSAL = _universal()
CELLS = [
    cell
    for cell in all_cells()
    if cell.axis in AXES and cell.id.split("/", 1)[1] in STEPS[cell.physics]
]


def _undeclared(case: str, overrides: tuple[str, ...], steps: int) -> list[str]:
    run_cfg = compose_case(case, [GRID, *overrides])
    solver, discretization = build_solver(run_cfg)
    catalog = solver.context.variables.catalog
    owners = {(part, name): spec.owner for (part, name), spec in catalog.specs.items()}
    with recording_reads() as reads:
        rollout_from_case_initialize(solver, run_cfg, discretization, steps=steps)
    missing = []
    for read in sorted(reads, key=lambda r: (r.reader.__name__, r.name)):
        owner = owners.get((read.partition, read.name))
        own = owner in {cls.__name__ for cls in read.reader.__mro__}
        if (
            read.partition in AUDITED
            and owner is not None
            and not own
            and read.name not in UNIVERSAL
            and read.name not in read.declared
        ):
            missing.append(f"{read.reader.__name__} reads {read.name!r}")
    return missing


@pytest.mark.parametrize("cell", CELLS, ids=lambda cell: cell.id)
def test_a_component_declares_what_it_reads_that_a_physics_may_lack(cell: Cell) -> None:
    case = PHYSICS[cell.physics].case

    assert _undeclared(case, cell.variants[0].overrides, cell.steps) == []


@pytest.mark.parametrize("physics", sorted(PHYSICS))
def test_a_physics_declares_what_it_reads_that_another_component_writes(
    physics: str,
) -> None:
    assert _undeclared(PHYSICS[physics].case, (), 3) == []


def test_the_kbc_collision_declares_the_scale_its_stabilizer_leaves() -> None:
    overrides = (
        "collision@case.collision=kbc",
        "++case.collision.stabilizer=null",
        "++case.collision.stabilizer={type: kbc}",
    )

    assert _undeclared(PHYSICS["weakly_compressible"].case, overrides, 3) == []


def test_recording_reads_leaves_the_carrier_class_as_it_found_it() -> None:
    """
    `get` comes from `Mapping`.

    Writing it back onto the class would give the class a
    `get` of its own, and the public snapshot, which lists what a class defines, would
    then depend on which tests ran before it.
    """
    before = {name: vars(PartitionView).get(name) for name in ("get", "__getitem__")}

    with recording_reads():
        pass

    assert {name: vars(PartitionView).get(name) for name in before} == before
