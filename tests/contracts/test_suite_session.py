# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`tests/support/session.py`: the environment the suite runs in.

The helpers are small, and the two invariants after them are the point: they fail on the
machine where the setup in `tests/conftest.py` is broken, which is the one that has a
GPU and many cores.
"""

from __future__ import annotations

import os

import pytest
import torch
from neurde.runtime.hydra.compose import compose_run_config
from tests.support.cases import CPU_OVERRIDES, compose_case, training_data
from tests.support.session import parallel_thread_pins, selects_gpu


@pytest.mark.parametrize(
    ("markexpr", "expected"),
    [
        ("not slow and not gpu", False),
        ("not gpu", False),
        ("slow", False),
        ("", False),
        ("gpu", True),
        ("gpu or slow", True),
        ("slow and gpu", True),
        ("not slow and gpu", True),
    ],
)
def test_a_marker_expression_selects_gpu_tests_only_when_it_asks_for_them(
    markexpr: str, expected: bool
) -> None:
    assert selects_gpu(markexpr) is expected


def test_workers_are_pinned_to_one_thread_unless_the_caller_sized_a_pool() -> None:
    assert parallel_thread_pins({}) == {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    assert parallel_thread_pins({"OMP_NUM_THREADS": "4"}) == {}
    assert parallel_thread_pins({"MKL_NUM_THREADS": "4"}) == {}


def test_the_suite_runs_on_the_cpu_unless_it_was_asked_for_gpu_tests(
    request: pytest.FixtureRequest,
) -> None:
    """A test that states no device falls through to ``cuda`` when one is visible, so on
    a GPU machine it computed something CI never does."""
    asked_for_gpu = selects_gpu(request.config.getoption("markexpr"))

    assert asked_for_gpu or torch.cuda.device_count() == 0


def test_a_parallel_worker_computes_with_the_threads_it_was_pinned_to(
    request: pytest.FixtureRequest,
) -> None:
    """In a worker the pools are the pinned (or the caller's) size; a serial run keeps
    torch's own count and is not held to one."""
    in_worker = hasattr(request.config, "workerinput")

    assert not in_worker or torch.get_num_threads() == int(
        os.environ["OMP_NUM_THREADS"]
    )


def test_the_record_a_training_run_reads_has_the_values_it_was_asked_for() -> None:
    """Whatever an earlier test of the process recorded of the same case."""
    grids = [
        compose_run_config(
            [
                *training_data(
                    "testing/minimal", [f"discretization.spatial.grid=[{n},{n}]"]
                ),
                "task=coarse_grain",
                *CPU_OVERRIDES,
            ]
        ).simulation.discretization.spatial.grid
        for n in (10, 12)
    ]

    assert grids == [[10, 10], [12, 12]]


def test_a_value_in_a_block_that_the_run_adds_is_left_out_of_the_record() -> None:
    """The record would hold the value and not the block, and would not compose."""
    run_cfg = compose_case(
        "testing/minimal_weakly",
        (
            "+forcing@physics.forcing_term=constant",
            "physics.forcing_term.force=[1.0e-3,0.0]",
        ),
        task="train_collision",
    )

    forcing = run_cfg.simulation.physics.forcing_term
    assert forcing is not None and forcing.type == "constant"
