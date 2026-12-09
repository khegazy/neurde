# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Every family is built by `build_solver` -> `from_run`: the run's blocks reach the
solver."""

from __future__ import annotations

import pytest
from neurde.logging import NeurdeProcessLog
from neurde.obstacles.case_obstacles import NO_OBSTACLES
from neurde.runtime.distributed.process import make_process_config
from neurde.simulation.access import solver_of
from neurde.solver.base.solver import BaseSolver
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from neurde.solver.lbm.solver import LBMSolver
from tests.support.cases import compose_case
from tests.support.contexts import case_context
from tests.support.solvers import CPU, build_finite_volume, build_solver

RUNTIME_CONTROL = [
    "+runtime_control.alarms.flow_delta.type=bulk",
    "+runtime_control.alarms.flow_delta.quantity=density",
    "+runtime_control.alarms.flow_delta.reduce=rel_l2_delta",
    "+runtime_control.alarms.flow_delta.mask=all",
    "+runtime_control.alarms.flow_delta.every_n=5",
]


def test_a_finite_volume_host_carries_the_runtime_control_its_case_states() -> None:
    """The finite-volume path used to drop it: the run came back with no control, and
    no error."""
    run_cfg = compose_case("sod/default", RUNTIME_CONTROL)

    control = build_finite_volume(run_cfg).runtime_control

    assert control is not None
    assert set(control.alarms) == {"flow_delta"}


@pytest.mark.parametrize(
    ("case", "family"),
    [("sod/default", FiniteVolumeSolver), ("testing/control_steady_stop", LBMSolver)],
)
def test_the_solver_type_names_the_family_that_is_built(
    case: str, family: type[BaseSolver]
) -> None:
    solver, _ = build_solver(compose_case(case))

    assert isinstance(solver_of(solver), family)


@pytest.mark.parametrize(
    ("case", "family", "builds_from"),
    [
        ("sod/default", LBMSolver, "lbm"),
        ("testing/control_steady_stop", FiniteVolumeSolver, "finite_volume"),
    ],
)
def test_a_family_refuses_the_solver_block_of_another(
    case: str, family: type[BaseSolver], builds_from: str
) -> None:
    run_cfg = compose_case(case)
    with pytest.raises(TypeError, match=f"builds from solver.type='{builds_from}'"):
        family.from_run(
            run_cfg,
            context=case_context(run_cfg),
            process_config=make_process_config(
                device=CPU, rank=0, world_size=1, is_distributed=False
            ),
            obstacles=NO_OBSTACLES,
            logger=NeurdeProcessLog.null("tests.solver.host"),
        )
