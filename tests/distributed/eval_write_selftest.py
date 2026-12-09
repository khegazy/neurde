#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Only the master rank writes what an eval produces (CPU + gloo).

Run from the repo root, after ``tests/distributed/test_eval_ranks.py`` wrote the rollout
(``EVAL_WRITE_DIR`` is its directory)::

    torchrun --nproc_per_node=2 tests/distributed/eval_write_selftest.py

Every mode runs: the one-step eval, the pointwise eval and a forecast with its figures
and its video. Each function that writes a file, draws a figure or renders a video
records the rank that calls it, and calls through (the video, which needs a video
encoder, does not). Rank 0 must be the only caller, and every kind must be called. Exits
0 on success and raises on a failed assertion.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path

import neurde.evaluation.eval_context as eval_context
import torch.distributed as dist
import yaml
from neurde.evaluation.eval_context import build_eval_context, run_eval
from neurde.logging.trackers.base import NullTracker
from tests.support.cases import compose_case

STEPS = 60
"""Rollout steps, as the parent wrote them."""

CALLS: list[tuple[str, int]] = []
"""The kind of each call and the rank that made it."""


def record(kind: str, original: Callable[..., object] | None = None) -> object:
    """Wrap *original* so that a call is recorded; without one the call does nothing."""

    def spy(*args: object, **kwargs: object) -> object:
        CALLS.append((kind, int(os.environ["RANK"])))
        if original is not None:
            return original(*args, **kwargs)
        return None

    return spy


def spy_on_outputs() -> None:
    """Record every call that writes, draws or renders in an eval."""
    for name, kind in (
        ("write_flat_array_file", "array file"),
        ("write_paired_forecast_file", "forecast file"),
        ("plot_forecast", "forecast figure"),
        ("plot_evaluation_result", "pointwise figure"),
    ):
        setattr(eval_context, name, record(kind, getattr(eval_context, name)))
    setattr(eval_context, "render_forecast_videos", record("video"))  # noqa: B010
    setattr(yaml, "dump", record("yaml", yaml.dump))  # noqa: B010


def _check(world_size: int, directory: Path) -> None:
    spy_on_outputs()
    run_cfg = compose_case(
        "testing/minimal",
        [
            f"paths.data_root={directory}",
            f"paths.run_dir={directory / 'eval'}",
            f"case.discretization.temporal.grid={STEPS}",
            "distributed=torchrun",
            "task.eval.training_eval.dataset.batch_size=2",
            "task.eval.forecast.times=[{start:[5],pred_lengths:[1,5]}]",
            "++task.eval.evaluate.times=[1]",
            "++task.eval.evaluate.observables=[density]",
            "+plots.forecast={}",
            "+plots.video={enabled:true,fps:5,duration_s:null}",
        ],
        task="eval_solver",
    )

    run_eval(build_eval_context(run_cfg), tracker=NullTracker())

    calls: list[list[tuple[str, int]]] = [[] for _ in range(world_size)]
    dist.all_gather_object(calls, CALLS)
    ranks_of = {
        kind: sorted({r for k, r in call_list if k == kind})
        for call_list in calls
        for kind, _ in call_list
    }
    assert set(ranks_of) == {
        "array file",
        "forecast file",
        "forecast figure",
        "pointwise figure",
        "video",
        "yaml",
    }, ranks_of
    assert all(ranks == [0] for ranks in ranks_of.values()), ranks_of
    # the master wrote what an eval leaves behind
    results = directory / "eval" / "results"
    assert (results / "training" / "metric_evals_all.h5").is_file()
    assert (results / "evaluate" / "evaluations.h5").is_file()
    assert (results / "forecast" / "forecast_t0-5.h5").is_file()


def _main() -> None:
    if "RANK" not in os.environ:
        print(
            "This script must be launched with torchrun, e.g.\n"
            "  torchrun --nproc_per_node=2 tests/distributed/eval_write_selftest.py",
            file=sys.stderr,
        )
        raise SystemExit(2)
    try:
        _check(int(os.environ["WORLD_SIZE"]), Path(os.environ["EVAL_WRITE_DIR"]))
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    _main()
