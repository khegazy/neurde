# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Build a composed surrogate solver via ``build_solver``."""

from __future__ import annotations

import pytest
import torch
from neurde import build_solver
from neurde.calculators import Calculator
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.process import single_process_config
from neurde.solver.base import BaseSolver
from neurde.solver.surrogate.rollout import SurrogateRollout
from neurde.solver.surrogate.solver import SurrogateSolver
from tests.support.cases import compose_case
from tests.support.lbm import lbm_solver
from tests.support.solvers import CPU, solver_for

CASE = "testing/minimal_compressible"


def test_surrogate_compose_builds_hosted_solver() -> None:
    run_cfg = compose_case(
        CASE,
        ["task=train_surrogate", "solver=surrogate", "surrogate=fno"],
    )
    solver = build_solver(
        run_cfg,
        process_config=single_process_config(device=CPU),
        logger=NeurdeProcessLog.null("tests.solver.surrogate"),
        discretization=run_cfg.simulation.discretization,
    )
    assert isinstance(solver, BaseSolver)
    assert isinstance(solver, SurrogateSolver)
    assert solver.__class__.__name__ == "FNOWrapper"
    assert isinstance(solver.rollout_entry, SurrogateRollout)


def test_a_surrogate_builds_on_a_case_with_obstacles() -> None:
    """A learned surrogate steps no obstacles; it ignores the case's rather than
    refusing."""
    run_cfg = compose_case(
        "flow_around_objects/cylinder",
        ["task=train_surrogate", "solver=surrogate", "surrogate=block_cnn"],
    )
    solver = build_solver(
        run_cfg,
        process_config=single_process_config(device=CPU),
        logger=NeurdeProcessLog.null("tests.solver.surrogate"),
        discretization=run_cfg.simulation.discretization,
    )
    assert isinstance(solver, SurrogateSolver)


@pytest.mark.parametrize(
    ("surrogate", "title"), [("fno", "FNO"), ("block_cnn", "block CNN")]
)
def test_a_built_surrogate_says_how_big_its_network_is(
    surrogate: str, title: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    run_cfg = compose_case(
        CASE, ["task=train_surrogate", "solver=surrogate", f"surrogate={surrogate}"]
    )

    build_solver(
        run_cfg,
        process_config=single_process_config(device=CPU),
        logger=NeurdeProcessLog("tests.solver.surrogate"),
        discretization=run_cfg.simulation.discretization,
    )

    assert any(
        f"Number of parameters in {title}:" in record.getMessage()
        for record in caplog.records
    )


def test_a_calculator_that_reads_the_velocity_set_refuses_a_surrogate_without_one() -> (
    None
):
    """A surrogate has a velocity set only once it projects onto observables; a calculator
    host without one used to fail on `None.integer_links` deep in the calculator."""
    run_cfg = compose_case(
        CASE,
        [
            "task=train_surrogate",
            "solver=surrogate",
            "surrogate=fno",
            "physics.output_variables=[vorticity]",
        ],
    )
    solver = build_solver(
        run_cfg,
        process_config=single_process_config(device=CPU),
        logger=NeurdeProcessLog.null("tests.solver.surrogate"),
        discretization=run_cfg.simulation.discretization,
    )
    assert isinstance(solver, SurrogateSolver)
    grid = tuple(run_cfg.simulation.discretization.spatial.grid or ())
    velocity = solver.numeric.zeros((1, len(grid), *grid))
    fields = solver.make_fields(observables={"velocity": velocity})
    calculator = Calculator(["vorticity"])

    calculator.apply(fields, solver, partition="observables")
    assert "vorticity" in fields.observables

    solver.lattice = None
    solver.stencil = None
    with pytest.raises(ValueError, match="no velocity set"):
        calculator.apply(fields, solver, partition="observables")


def test_a_surrogate_reads_the_cells_around_a_cell_where_an_lbm_would() -> None:
    """The derivatives of a surrogate's observables are the LBM's: the same cells for the
    same grid, with no stream to build them."""
    run_cfg = compose_case(
        CASE,
        [
            "task=train_surrogate",
            "solver=surrogate",
            "surrogate=fno",
            "physics.output_variables=[vorticity]",
        ],
    )
    solver = build_solver(
        run_cfg,
        process_config=single_process_config(device=CPU),
        logger=NeurdeProcessLog.null("tests.solver.surrogate"),
        discretization=run_cfg.simulation.discretization,
    )
    assert isinstance(solver, SurrogateSolver)
    reference = lbm_solver(solver_for(CASE))
    field = torch.zeros(1, 1, *reference.context.layout.local_grid)

    assert solver.stencil is not None
    got = solver.stencil.shift_indices(field)
    want = reference.stencil.shift_indices(field)
    assert all(torch.equal(g, w) for g, w in zip(got, want, strict=True))
