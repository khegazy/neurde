#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The run's statistics and FLOPs over real ranks (CPU + gloo).

Run from the repo root so ``import neurde`` resolves::

    torchrun --nproc_per_node=2 tests/distributed/stats_reduction_selftest.py

Each rank counts its own work; the gathered, reduced numbers must be the run's on every
rank, and the order of ranks must not matter. Exits 0 on success and raises on the first
failed assertion.
"""

from __future__ import annotations

import os
import sys

import torch.distributed as dist
from neurde.runtime.distributed.collectives import gather_across_ranks
from neurde.simulation.flops import FlopCount, flop_log_dict
from neurde.simulation.statistics import SimulationStatistics, SolverStepStats


def _check(rank: int, world_size: int) -> None:
    gathered = gather_across_ranks({"rank": rank}, world_size=world_size)
    assert [item["rank"] for item in gathered] == list(range(world_size)), gathered

    flops = SimulationStatistics()
    flops.record("flops.collision", FlopCount(100 * (rank + 1)))
    total = flop_log_dict(
        SimulationStatistics.across_ranks(
            gather_across_ranks(flops, world_size=world_size)
        ),
        4,
    )
    expected = sum(100 * (r + 1) for r in range(world_size))
    assert total["flops/cumulative"] == expected, (total, expected)

    bag = SimulationStatistics(log_every_n=2)
    bag.record(
        "lbm.entropic",
        SolverStepStats(iter_mean=float(rank + 1), iter_max=float(10 * (rank + 1))),
    )
    reduced = SimulationStatistics.across_ranks(
        gather_across_ranks(bag, world_size=world_size)
    )
    summary = reduced.to_summary_dict()["lbm.entropic"]
    assert summary["iter_mean_avg"] == sum(range(1, world_size + 1)) / world_size
    assert summary["iter_max"] == 10.0 * world_size


def _main() -> None:
    if "RANK" not in os.environ:
        print(
            "This script must be launched with torchrun, e.g.\n"
            "  torchrun --nproc_per_node=2 tests/distributed/stats_reduction_selftest.py",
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
