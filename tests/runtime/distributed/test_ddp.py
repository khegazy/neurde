# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/runtime/distributed/ddp.py`: what data-parallel wrapping must not broadcast.

`DistributedDataParallel` broadcasts every buffer from rank 0 at each forward by
default, which is wrong for two kinds this repository has: rank-local geometry under
domain decomposition, and a model's own data-normalization running statistics.
Neither failure is visible in a result -- the run completes and the numbers are merely
wrong -- so the contract is pinned here.

These run single-process: what is under test is which buffers are identified and what
the wrapper does, not the collective itself. The statistics are the ones a real batch
`Normalize` registers when it sees real fields; the geometry is a real solver's. The
two-rank gate is the `distributed`-marked suite.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from neurde.config.common.normalization import BatchNormalizationConfig
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.normalization import Normalize
from neurde.runtime.distributed.ddp import (
    RUNNING_STAT_NAMES,
    broadcast_running_stats,
    running_stat_buffers,
    wrap_ddp,
)
from neurde.runtime.distributed.process import (
    end_process,
    init_process,
    single_process_config,
)
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.contexts import case_context
from tests.support.externals import one_rank_launcher
from tests.support.solvers import fresh_solver_for
from torch.nn.parallel import DistributedDataParallel

STATISTICS = {
    f"data_normalizations.observables_{variable}.{name}"
    for variable in ("density", "velocity")
    for name in RUNNING_STAT_NAMES
}


@pytest.fixture
def batch_normalized() -> Normalize:
    """A batch-normalizing model that has seen real fields, so its statistics exist."""
    context = case_context(compose_case("testing/minimal", UNIT_VARIANTS["lattice"]))
    model = Normalize(
        context=context,
        data_normalization=BatchNormalizationConfig(),
        logger=NeurdeProcessLog.null("neurde.tests"),
    )
    model.consumes = ("observables",)
    generator = torch.Generator().manual_seed(0)
    fields = Fields.ephemeral(
        observables={
            "density": 1.0 + torch.rand(1, 1, 4, 4, generator=generator).double(),
            "velocity": torch.rand(1, 2, 4, 4, generator=generator).double(),
        },
        units="lattice",
        data_normalization="none",
    )
    model.normalize_units_data(fields)
    return model


def test_running_statistics_are_found_by_name(batch_normalized: Normalize) -> None:
    names = {name for name, _ in running_stat_buffers(batch_normalized)}
    assert names == STATISTICS


def test_the_statistics_of_a_batch_norm_layer_are_not_found() -> None:
    """A network's own `BatchNorm` holds a `running_mean`, which is no data history."""
    assert running_stat_buffers(nn.BatchNorm2d(3)) == []


def test_a_solvers_rank_local_geometry_is_not_a_running_statistic() -> None:
    """
    A mask or index is rank-local under decomposition, and is not an EMA either way.

    It must not be swept into the statistics broadcast: each rank owns a different
    slice, so rank 0's would be the wrong answer everywhere else.
    """
    solver = fresh_solver_for(
        "flow_around_objects/cylinder", "discretization.spatial.grid=[16,16]"
    )
    assert list(solver.named_buffers()), "the solver must hold buffers to sweep"
    assert running_stat_buffers(solver) == []


def test_statistics_on_a_component_below_a_solver_are_found_beside_its_geometry(
    batch_normalized: Normalize,
) -> None:
    """A solver's statistics live on its components, one level down or more."""
    solver = fresh_solver_for(
        "flow_around_objects/cylinder", "discretization.spatial.grid=[16,16]"
    )
    solver.add_module("closure", batch_normalized)

    names = {name for name, _ in running_stat_buffers(solver)}

    assert names == {f"closure.{name}" for name in STATISTICS}


def test_broadcast_is_a_no_op_without_a_process_group(
    batch_normalized: Normalize,
) -> None:
    """Single-process training calls the same path and must not raise."""
    before = {
        name: buffer.clone() for name, buffer in running_stat_buffers(batch_normalized)
    }

    broadcast_running_stats(batch_normalized)

    for name, buffer in running_stat_buffers(batch_normalized):
        torch.testing.assert_close(buffer, before[name], rtol=0, atol=0)


def test_a_single_process_run_is_not_wrapped(batch_normalized: Normalize) -> None:
    config = single_process_config(device=torch.device("cpu"))
    assert wrap_ddp(batch_normalized, config) is batch_normalized


def test_a_cpu_run_wraps_a_module_without_a_device_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DDP takes ``device_ids=None`` for a CPU module and refuses ``[0]``."""
    one_rank_launcher(monkeypatch)
    try:
        config = init_process(backend="gloo", device_type="cpu")
        module = nn.Linear(2, 2)

        wrapped = wrap_ddp(module, config)

        assert isinstance(wrapped, DistributedDataParallel)
        assert wrapped.device_ids is None
        assert wrapped.module is module
        assert wrapped(torch.ones(1, 2)).shape == (1, 2)
    finally:
        end_process()
