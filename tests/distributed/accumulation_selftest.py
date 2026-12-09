#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A batch's micro-batch split over real ranks (CPU + gloo).

Run from the repo root so ``import neurde`` resolves::

    torchrun --nproc_per_node=2 tests/distributed/accumulation_selftest.py

The ranks' devices have different free memory, as real GPUs do, so each rank alone
would split its batch differently. A micro-batch is a rollout with collectives inside
it, so the ranks must all run the same number of them: the split every rank takes is the
one the most constrained rank needs. Exits 0 on success and raises on a failed assertion.
"""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, cast

import pytest
import torch
import torch.distributed as dist
from neurde.training.accumulation import AccumulationPlan
from tests.support.externals import device_memory

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel

BATCH = 4
FREE_GB = {0: 1000.0, 1: 0.001}
"""Free device memory per rank: rank 0 fits the whole batch, rank 1 one sample."""


def _check(rank: int, world_size: int) -> None:
    plan = AccumulationPlan(
        model_type="lbm",
        device=torch.device("cpu"),
        memory_scale=1.0,
        micro_batch_size=None,
        world_size=world_size,
    )
    plan.forward_mem_unit = 1.0
    input_observables = {
        "time": torch.zeros(BATCH, 1, dtype=torch.float64),
        "time_index": torch.zeros(BATCH, 1, dtype=torch.int64),
    }
    target_observables = {
        "time_index": torch.tensor([1, 2]).expand(BATCH, 1, -1).clone()
    }
    with pytest.MonkeyPatch.context() as monkeypatch:
        device_memory(monkeypatch, used=0.0, free=FREE_GB[rank])
        # not a run that acts on the clock: the plan splits by memory alone
        model = cast("DistributedNeurdeModel", torch.nn.Linear(1, 1))
        plan.plan(model, input_observables, target_observables, pred_length=2)
    assert (plan.n_accum_steps, plan.accum_batch_size) == (BATCH, 1), plan.__dict__
    assert plan.max_grad_evals == 1, plan.__dict__


def _main() -> None:
    if "RANK" not in os.environ:
        print(
            "This script must be launched with torchrun, e.g.\n"
            "  torchrun --nproc_per_node=2 tests/distributed/accumulation_selftest.py",
            file=sys.stderr,
        )
        raise SystemExit(2)
    dist.init_process_group(backend="gloo", init_method="env://")
    try:
        _check(int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]))
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _main()
