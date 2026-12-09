#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Distributed halo exchange smoke test (CPU + gloo).

Run from the repo root so ``import neurde`` resolves::

    torchrun --nproc_per_node=4 tests/distributed/distributed_halo_selftest.py

For a 2x2 mesh you must use exactly 4 processes. The script exits 0 on success
and raises on the first failed assertion (non-zero exit).

This exercises real ``torch.distributed`` P2P (including the periodic case where
``minus_rank == plus_rank`` on an axis with only two ranks), without needing
GPUs or NCCL.
"""

from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist
from neurde.config.components.domain_decomposition import DomainDecompositionConfig
from neurde.runtime.distributed.domain import build_domain_decomposition
from neurde.runtime.distributed.halo import exchange_halo
from neurde.runtime.distributed.process import ProcessConfig


def _process_config(device: torch.device) -> ProcessConfig:
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    return ProcessConfig(
        rank=rank,
        world_size=world_size,
        is_distributed=True,
        is_master=rank == 0,
        device=device,
        seed_offset=rank,
    )


def test_1d_periodic_four_ranks() -> None:
    """1x4 periodic mesh: distinct minus/plus peers; ghost values == neighbor ranks."""
    device = torch.device("cpu")
    pc = _process_config(device)
    rank = pc.rank

    dd = build_domain_decomposition(
        global_grid=[12],
        process_config=pc,
        decomposition_config=DomainDecompositionConfig.model_validate(
            {
                "enabled": True,
                "mesh_shape": [4],
                "halo_width": 1,
            }
        ),
        periodic=True,
    )
    assert dd.enabled, "DD should be enabled for world_size>1"
    assert dd.local_grid == (3,)
    nbr0 = dd.axis_neighbors[0]
    minus_r, plus_r = nbr0.minus, nbr0.plus
    assert minus_r is not None and plus_r is not None

    dt = torch.float64
    x = torch.full((1, 1, 3), float(rank), dtype=dt, device=device)
    out = exchange_halo(x, dd)
    assert out.shape == (1, 1, 5), out.shape
    torch.testing.assert_close(
        out[:, :, 0], torch.full((1, 1), float(minus_r), dtype=dt)
    )
    torch.testing.assert_close(
        out[:, :, -1], torch.full((1, 1), float(plus_r), dtype=dt)
    )
    torch.testing.assert_close(out[:, :, 1:4], x)


def test_2d_periodic_two_by_two() -> None:
    """2x2 periodic mesh: same-peer axis + corner halos; check core and face centers."""
    device = torch.device("cpu")
    pc = _process_config(device)
    rank = pc.rank

    dd = build_domain_decomposition(
        global_grid=[8, 8],
        process_config=pc,
        decomposition_config=DomainDecompositionConfig.model_validate(
            {
                "enabled": True,
                "mesh_shape": [2, 2],
                "halo_width": 1,
            }
        ),
        periodic=True,
    )
    assert dd.enabled
    assert dd.local_grid == (4, 4)
    lx, ly = dd.local_grid
    h0, h1 = dd.halo_widths[0], dd.halo_widths[1]

    dt = torch.float64
    x = torch.full((1, 1, lx, ly), float(rank), dtype=dt, device=device)
    out = exchange_halo(x, dd)
    assert out.shape == (1, 1, lx + 2 * h0, ly + 2 * h1), out.shape

    # Core unchanged
    core = out[:, :, h0 : h0 + lx, h1 : h1 + ly]
    torch.testing.assert_close(core, x)

    # Face-centre strips (avoid halo-halo corners): ghosts should match neighbor rank
    n0 = dd.axis_neighbors[0]
    n1 = dd.axis_neighbors[1]
    assert n0.minus is not None and n0.plus is not None
    assert n1.minus is not None and n1.plus is not None

    mid_y = h1 + ly // 2
    mid_x = h0 + lx // 2
    torch.testing.assert_close(
        out[:, :, :h0, mid_y : mid_y + 1],
        torch.full((1, 1, h0, 1), float(n0.minus), dtype=dt),
    )
    torch.testing.assert_close(
        out[:, :, h0 + lx :, mid_y : mid_y + 1],
        torch.full((1, 1, h0, 1), float(n0.plus), dtype=dt),
    )
    torch.testing.assert_close(
        out[:, :, mid_x : mid_x + 1, :h1],
        torch.full((1, 1, 1, h1), float(n1.minus), dtype=dt),
    )
    torch.testing.assert_close(
        out[:, :, mid_x : mid_x + 1, h1 + ly :],
        torch.full((1, 1, 1, h1), float(n1.plus), dtype=dt),
    )


def _main() -> None:
    if "RANK" not in os.environ:
        print(
            "This script must be launched with torchrun, e.g.\n"
            "  torchrun --nproc_per_node=4 tests/distributed/distributed_halo_selftest.py",
            file=sys.stderr,
        )
        raise SystemExit(2)

    dist.init_process_group(backend="gloo", init_method="env://")
    try:
        test_1d_periodic_four_ranks()
        dist.barrier()
        test_2d_periodic_two_by_two()
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _main()
