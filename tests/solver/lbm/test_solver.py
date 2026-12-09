# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/solver/lbm/solver.py`: what the rollout's progress line shows, and how a
observable-only initial condition seeds the populations (and what it refuses)."""

from __future__ import annotations

from collections.abc import Callable
from operator import attrgetter
from typing import cast

import pytest
import torch
from neurde.fields import Fields
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.rollout_results import forecast_on
from tests.support.contexts import sharded_domain
from tests.support.externals import single_rank_process_group
from tests.support.lbm import empty_equilibria, lbm_solver
from tests.support.sod_strip import (
    STRIP_GRID,
    sod_strip,
    sod_strip_fields,
    sod_strip_observables,
)
from tests.support.solvers import fresh_solver_for, rollout_clock, solver_for


def test_the_snapshot_suffix_shows_the_convective_time_and_the_time_unit() -> None:
    solver = lbm_solver(fresh_solver_for("testing/minimal_weakly"))
    solver.convection.convection_time_ref = torch.tensor(100.0, dtype=torch.float64)
    fields = rollout_clock(solver, accepted_steps=100)
    # The symbol table is read-only to the library; the test sets the symbol it asserts.
    cast("dict[str, str]", solver.context.units.system.symbols)["time"] = "step"

    suffix = solver.rollout_snapshot_suffix(accepted_step=100, t=2.0, fields=fields)

    assert "t_conv=1" in suffix
    assert "t_unit=step" in suffix


# ----------------------------- the observable-only initial condition ----------------------------- #
#
# Each of these asks what a careless case hook would do and whether the code notices. They
# found real defects when first written: ``forward`` decided "observable-only" by ``not dists``,
# so a dict holding SOME of the advected labels skipped seeding and died inside the
# collision with a bare ``KeyError`` far from the cause; and the analytic non-equilibrium
# hook applied whatever it was handed, so a hook returning an unknown label, a mismatched
# shape or a non-dict produced an opaque ``KeyError`` or broadcast error that never named
# the hook.


def test_partially_supplied_populations_are_refused_at_the_cause() -> None:
    """
    An IC that returns SOME populations is neither observable-only nor complete.

    ``forward`` used to decide by ``not dists``, so this case skipped seeding and then
    failed inside the collision operator -- which reads ``F`` itself -- with a bare
    ``KeyError`` nowhere near the initializer that caused it. The error now names the
    missing label and the choice the author has to make.
    """
    solver = sod_strip()
    partial = {"F": torch.zeros((1, 9, *STRIP_GRID), dtype=torch.float64)}  # no G
    fields = sod_strip_fields(solver, dists=partial)
    with pytest.raises(ValueError, match="missing"):
        solver(fields, pred_length=1, save_results=False)


def test_a_missing_required_observable_names_the_field() -> None:
    """An observable-only IC that forgets temperature must say so."""
    solver = sod_strip()
    observables = sod_strip_observables(solver)
    del observables["temperature"]
    fields = sod_strip_fields(solver, observables=observables)
    with pytest.raises(Exception, match="temperature"):
        kinetic_solver_of(solver).seed_populations_from_observables(fields)


@pytest.mark.parametrize(
    ("correction", "error", "message"),
    [
        pytest.param(
            lambda _s, obs: {"NOT_A_LABEL": torch.zeros(1)},
            KeyError,
            "does not advect",
            id="unadvected_label",
        ),
        pytest.param(
            lambda _s, obs: {"F": torch.zeros((1, 3, 2, 2), dtype=torch.float64)},
            ValueError,
            "broadcast silently",
            id="mismatched_shape",
        ),
        pytest.param(
            lambda _s, obs: [1, 2, 3], TypeError, "must return", id="non_dict"
        ),
    ],
)
def test_a_bad_population_corrector_is_refused_naming_the_hook(
    correction: Callable[[object, object], object],
    error: type[Exception],
    message: str,
) -> None:
    """
    A case's population corrector is an extension point authors write, so its failure
    has to point back at them rather than surface as a dict lookup deep in the solver.

    The contract is ``{label: tensor}`` of the advected labels' shape: a wrong
    shape must raise, never broadcast (silent broadcasting yields a different physical
    initial state, so the run would look fine and be wrong).
    """
    solver = sod_strip()
    with pytest.raises(error, match=message):
        kinetic_solver_of(solver).seed_populations_from_observables(
            sod_strip_fields(solver), population_corrector=correction
        )


def test_batch_normalization_tolerates_an_observable_only_ic() -> None:
    """
    ``batch`` mode seeds populations too.

    Batch normalization takes a different path (per-step mean/std, no characteristic
    scales) and skips the system-parameter transform, so the seeding step has to work
    without either. Scope is observable-only seeding at ``pred_length=1`` only: multi-step
    compressible rollouts under batch are unsupported (dists are z-scored each step); see
    ``docs/notes/issues/batch_normalization_full_rollout.md``.
    """
    solver = sod_strip(normalization_type="batch", steps=2)
    dists, _ = forecast_on(
        solver(sod_strip_fields(solver), pred_length=1, save_results=False)
    )
    assert "F" in dists


def test_an_lbm_solver_without_equilibria_refuses_to_compute_them() -> None:
    solver = empty_equilibria(fresh_solver_for("testing/minimal"))

    with pytest.raises(RuntimeError, match="equilibria"):
        solver.compute_equilibrium_populations(Fields.empty())


@pytest.mark.parametrize(
    ("case", "energy"),
    [
        pytest.param("testing/minimal_compressible", "G", id="compressible"),
        pytest.param("testing/minimal", None, id="isothermal"),
    ],
)
def test_the_thermal_label_is_the_energy_population_when_its_equilibrium_is_built(
    case: str, energy: str | None
) -> None:
    solver = lbm_solver(fresh_solver_for(case))

    assert solver.thermal_label() == energy


@pytest.mark.parametrize(
    ("component", "named"),
    [
        pytest.param("physics", "LBMCompressibleFluids physics", id="physics"),
        pytest.param("collision", "EntropicBGK collision", id="collision"),
        pytest.param("collision.stabilizer", "Piecewise stabilizer", id="stabilizer"),
    ],
)
def test_a_read_nothing_declares_is_refused_whichever_component_makes_it(
    component: str, named: str
) -> None:
    solver = fresh_solver_for("testing/minimal_compressible")
    solver = lbm_solver(solver)
    catalog = solver.context.variables.catalog

    assert solver.refuse_unmet_reads(catalog) is None
    attrgetter(component)(solver).reads = frozenset({"nothing_declares_this"})
    with pytest.raises(ValueError, match=f"the {named} reads"):
        solver.refuse_unmet_reads(catalog)


def test_an_equilibrium_that_reads_nothing_declares_nothing_a_prescription_can_fix() -> (
    None
):
    equilibrium = lbm_solver(
        fresh_solver_for("testing/minimal_compressible")
    ).equilibria["F"]
    observables = ("density", "velocity", "temperature")

    assert equilibrium.cell_local
    assert equilibrium.fixed_by(observables)
    equilibrium.reads = frozenset()
    assert not equilibrium.fixed_by(observables)


def test_a_decomposed_run_builds_its_obstacles_on_its_own_brick() -> None:
    """An obstacle is made on the global grid; each rank keeps its brick of it before
    the walls are set up, so the solid cells of the ranks tile the obstacle."""
    case = (
        "flow_around_objects/cylinder",
        "case.obstacles.0.wall.reconstruction=halfway",
    )
    whole = lbm_solver(solver_for(*case)).obstacles.case.link_walls
    assert whole
    cells = 0
    with single_rank_process_group():
        for rank in range(2):
            domain = sharded_domain((500, 300), mesh_shape=(2, 1), rank=rank)
            solver = lbm_solver(fresh_solver_for(*case, domain=domain))

            link_walls = solver.obstacles.case.link_walls
            assert link_walls and solver.obstacles.walls is not None
            assert tuple(link_walls[0].mask.shape) == domain.local_grid
            assert [b.geometry for b in solver.obstacles.walls.bound_obstacles] == list(
                link_walls
            )
            cells += int(link_walls[0].mask.sum())

    assert cells == int(whole[0].mask.sum())
