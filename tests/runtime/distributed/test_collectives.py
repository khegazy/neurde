# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/runtime/distributed/collectives.py`: what a run may ask of its process
group."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from neurde.runtime.distributed.collectives import (
    all_reduce_scalar,
    barrier,
    gather_across_ranks,
    multi_rank_ready,
    process_group_ready,
)
from tests.support.apps import REPO_ROOT
from tests.support.externals import single_rank_process_group, spy_on_all_reduce

_GATHER_FROM_TWO_RANKS = """
import json, sys
import torch.distributed as dist
from neurde.runtime.distributed.collectives import gather_across_ranks

rank, store = int(sys.argv[1]), sys.argv[2]
dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=2)
gathered = gather_across_ranks(None if rank == 0 else "from rank 1", world_size=2)
print(json.dumps(gathered))
dist.destroy_process_group()
"""


@pytest.mark.parametrize(
    "op", [dist.ReduceOp.SUM, dist.ReduceOp.MAX], ids=["sum", "max"]
)
def test_a_multi_rank_job_reduces_the_scalar_over_the_group(
    monkeypatch: pytest.MonkeyPatch, op: dist.ReduceOp.RedOpType
) -> None:
    calls = spy_on_all_reduce(monkeypatch)

    with single_rank_process_group():
        reduced = all_reduce_scalar(3.5, op=op, world_size=2)

    assert reduced == 3.5
    assert len(calls) == 1
    torch.testing.assert_close(calls[0], torch.tensor(3.5, dtype=torch.float64))


def test_a_single_rank_job_returns_the_scalar_without_reducing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = spy_on_all_reduce(monkeypatch)

    with single_rank_process_group():
        reduced = all_reduce_scalar(3.5, world_size=1)

    assert reduced == 3.5
    assert calls == []


def test_there_is_no_process_group_until_one_is_made() -> None:
    assert not process_group_ready()

    with single_rank_process_group():
        assert process_group_ready()

    assert not process_group_ready()


@pytest.mark.parametrize(
    ("world_size", "group", "ready"),
    [
        pytest.param(1, True, False, id="one-rank-with-a-group"),
        pytest.param(2, False, False, id="many-ranks-no-group"),
        pytest.param(2, True, True, id="many-ranks-with-a-group"),
    ],
)
def test_a_job_is_multi_rank_only_with_several_ranks_and_a_group(
    world_size: int, group: bool, ready: bool
) -> None:
    if group:
        with single_rank_process_group():
            assert multi_rank_ready(world_size) is ready
    else:
        assert multi_rank_ready(world_size) is ready


def test_a_barrier_waits_only_when_there_are_several_ranks_in_a_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waited: list[bool] = []
    monkeypatch.setattr(dist, "barrier", lambda: waited.append(True))

    barrier(2)
    with single_rank_process_group():
        barrier(1)
        assert waited == []
        barrier(2)

    assert waited == [True]


def test_a_single_rank_job_gathers_its_own_object() -> None:
    assert gather_across_ranks(None, world_size=1) == [None]
    assert gather_across_ranks({"rank": 0}, world_size=1) == [{"rank": 0}]


def test_a_rank_that_sends_none_keeps_its_place_in_the_gather(tmp_path: Path) -> None:
    """Two real gloo ranks on a file store: rank 0 sends ``None``, rank 1 a string."""
    store = tmp_path / "store"
    ranks = [
        subprocess.Popen(
            [sys.executable, "-c", _GATHER_FROM_TWO_RANKS, str(rank), str(store)],
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for rank in range(2)
    ]
    outputs = [rank.communicate(timeout=120) for rank in ranks]

    for rank, (stdout, stderr) in zip(ranks, outputs, strict=True):
        assert rank.returncode == 0, stderr[-2000:]
        assert json.loads(stdout) == [None, "from rank 1"]
