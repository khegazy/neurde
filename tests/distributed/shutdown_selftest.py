#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A shutdown request that one rank receives stops every rank at the same step (CPU + gloo).

Run from the repo root, after ``tests/distributed/test_shutdown_agreement.py`` wrote the
rollout (``SHUTDOWN_DIR`` is its directory)::

    torchrun --nproc_per_node=2 tests/distributed/shutdown_selftest.py

Rank 1 requests a shutdown in its third training step, as a signal or the walltime
would. Rank 0 receives none. Both ranks must leave the loop after that step. A rank that
left alone would leave the other in its next collective. Exits 0 on success and raises
on a failed assertion.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import tests.support.training as support
import torch
import torch.distributed as dist
from neurde.utils import signal_handler

STEPS = 40
"""Rollout steps that leave more than three batches for each rank."""

STOP = 3
"""The step of the request."""


def _check(rank: int, world_size: int, directory: Path) -> None:
    # The parent wrote the rollout; the ranks must not write one file at once.
    setattr(support, "written_rollout", lambda *args, **kwargs: directory / "unused")  # noqa: B010
    trainer, model = support.trainer_for(
        "testing/minimal",
        task="train_solver",
        tmp_path=directory,
        steps=STEPS,
        grid=(4, 4),
        batch_size=2,
    )
    assert len(trainer.train_loader) > STOP
    calls = 0

    def request_in_the_third_step(
        module: torch.nn.Module, args: object, output: object
    ) -> None:
        nonlocal calls
        if rank == 1 and module.training:
            calls += 1
            if calls == STOP:
                signal_handler.request_shutdown()

    model.register_forward_hook(request_in_the_third_step)

    trainer.train(model=model)

    steps: list[int] = [0] * world_size
    dist.all_gather_object(steps, trainer.train_state.global_step)
    assert steps == [STOP] * world_size, steps
    # every rank knows of the request afterwards
    assert signal_handler.shutdown_requested(), rank


def _main() -> None:
    if "RANK" not in os.environ:
        print(
            "This script must be launched with torchrun, e.g.\n"
            "  torchrun --nproc_per_node=2 tests/distributed/shutdown_selftest.py",
            file=sys.stderr,
        )
        raise SystemExit(2)
    dist.init_process_group(backend="gloo", init_method="env://")
    signal_handler.clear_shutdown_request()
    try:
        _check(
            int(os.environ["RANK"]),
            int(os.environ["WORLD_SIZE"]),
            Path(os.environ["SHUTDOWN_DIR"]),
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _main()
