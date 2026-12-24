# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/utils/nvtx.py`: named stages for Nsight Systems, off unless asked for."""

from __future__ import annotations

import pytest
import torch
import torch._dynamo
from neurde.config.common.discretization import resolve_discretization
from neurde.utils.nvtx import NVTX_ENV, nvtx_range
from tests.support.cases import compose_case
from tests.support.externals import nvtx_calls
from tests.support.solvers import fresh_solver_for, steps_from_case_initialize
from torch._dynamo.utils import counters


def staged(x: torch.Tensor) -> torch.Tensor:
    with nvtx_range("outer"):
        with nvtx_range("inner"):
            y = x * 2.0
        z = y + 1.0
    return z


def test_no_range_reaches_the_profiler_unless_the_environment_asks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(NVTX_ENV, raising=False)
    calls = nvtx_calls(monkeypatch)

    staged(torch.ones(3))

    assert calls == []


def test_ranges_nest_in_the_order_they_are_entered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(NVTX_ENV, "1")
    calls = nvtx_calls(monkeypatch)

    staged(torch.ones(3))

    assert calls == ["push outer", "push inner", "pop", "pop"]


def test_a_range_is_closed_when_its_stage_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(NVTX_ENV, "1")
    calls = nvtx_calls(monkeypatch)

    with pytest.raises(ZeroDivisionError):
        with nvtx_range("failing"):
            1 / 0  # noqa: B018

    assert calls == ["push failing", "pop"]


def test_a_traced_function_keeps_one_graph_and_emits_no_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(NVTX_ENV, "1")
    calls = nvtx_calls(monkeypatch)
    x = torch.ones(3)

    traced = torch.compile(staged, fullgraph=True, backend="eager")

    torch.testing.assert_close(traced(x), staged(x))
    assert calls == ["push outer", "push inner", "pop", "pop"]


LBM_STAGES = ["step", "begin_trial", "collide_advect", "collide", "comm", "advect"] + [
    "domain_faces",
    "post_stream",
    "post_advect",
]
LOOP_STAGES = ["runtime_control", "nonfinite_check"]


def test_a_graph_break_inside_a_range_is_an_ordinary_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(NVTX_ENV, "1")
    nvtx_calls(monkeypatch)
    torch._dynamo.reset()
    counters.clear()

    def broken(x: torch.Tensor) -> torch.Tensor:
        with nvtx_range("stage"):
            y = x * 2.0
            torch._dynamo.graph_break()
            z = y + 1.0
        return z

    torch.compile(broken, backend="eager")(torch.ones(3))

    assert counters["graph_break"]
    assert not any("ContextWrapping" in reason for reason in counters["graph_break"])


@pytest.mark.parametrize(
    ("case", "stages"),
    [
        (
            "testing/minimal_compressible",
            [*LBM_STAGES, "observables", "equilibrium", "judge", *LOOP_STAGES],
        ),
        ("testing/minimal", [*LBM_STAGES, "finish_forced_step", "judge", *LOOP_STAGES]),
        (
            "testing/finite_volume_2d_uniform",
            ["step", "begin_trial", "collide_advect", "force_stage", "collide"]
            + [
                "comm",
                "advect",
                "post_advect",
                "observables",
                "equilibrium",
                "ibm_fills",
            ]
            + ["judge", *LOOP_STAGES],
        ),
    ],
)
def test_an_accepted_step_goes_through_its_stages_in_order(
    case: str, stages: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_cfg = compose_case(case)
    discretization = resolve_discretization(run_cfg.simulation.discretization)
    solver = fresh_solver_for(case)
    monkeypatch.setenv(NVTX_ENV, "1")
    calls = nvtx_calls(monkeypatch)

    steps_from_case_initialize(solver, run_cfg, discretization, steps=1)

    pushed = [call.removeprefix("push ") for call in calls if call != "pop"]
    remaining = iter(pushed)
    assert all(stage in remaining for stage in stages)
    assert calls.count("pop") == len(pushed)
