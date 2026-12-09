# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
How a trainer plans a batch: `neurde/training/accumulation.py`.

The split of a batch's targets into consecutive and spaced runs and the memory budget
that divides it into micro-batches, on real trainers over real tiny rollouts.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from hypothesis import given
from tests.support import strategies as st_k
from tests.support.externals import device_memory
from tests.support.training import (
    consecutive_map_of,
    plan_accumulation,
    plan_for_batch,
    record_forward_memory,
    trainer_for,
)

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.training.train import TrainerClass

    # ---- how a horizon splits into runs --------------------------------------------------


@pytest.mark.parametrize(
    ("input_time_index", "relative", "expected"),
    [
        pytest.param(0, [1], [(True, 1)], id="one-step"),
        pytest.param(0, [1, 2, 3, 4, 5], [(True, 5)], id="all-consecutive"),
        pytest.param(0, [3, 6, 9, 12], [(False, 4)], id="all-spaced"),
        pytest.param(0, [5], [(False, 1)], id="one-target-far-ahead"),
        pytest.param(7, [1, 2, 3], [(True, 3)], id="later-input-frame"),
        pytest.param(
            0, [1, 2, 5], [(True, 2), (False, 1)], id="consecutive-then-spaced"
        ),
        pytest.param(
            0, [3, 4, 5], [(False, 1), (True, 2)], id="spaced-then-consecutive"
        ),
        pytest.param(
            0,
            [1, 4, 5, 8],
            [(True, 1), (False, 1), (True, 1), (False, 1)],
            id="alternating",
        ),
        pytest.param(
            0, [1, 5, 6, 7, 8], [(True, 1), (False, 1), (True, 3)], id="long-tail"
        ),
    ],
)
def test_a_horizon_splits_into_alternating_consecutive_and_spaced_runs(
    tmp_path: Path,
    input_time_index: int,
    relative: list[int],
    expected: list[tuple[bool, int]],
) -> None:
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path)

    split = consecutive_map_of(
        trainer,
        model,
        input_time_index=input_time_index,
        target_time_index=[input_time_index + r for r in relative],
    )

    assert split == expected


@pytest.mark.parametrize(
    ("relative", "expected"),
    [
        pytest.param(1, [(True, 1)], id="next-frame"),
        pytest.param(4, [(False, 1)], id="spaced"),
    ],
)
def test_a_single_frame_target_has_a_bare_time_index(
    tmp_path: Path, relative: int, expected: list[tuple[bool, int]]
) -> None:
    """A non-temporal sample carries one target whose time index has no time axis."""
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path)

    split = consecutive_map_of(
        trainer,
        model,
        input_time_index=2,
        target_time_index=[2 + relative],
        temporal=False,
    )

    assert split == expected


@pytest.mark.property
@given(horizon=st_k.target_horizons())
def test_runs_cover_every_target_and_alternate_by_step_size(
    horizon: st_k.TargetHorizon,
    _split_trainer: tuple[TrainerClass, DistributedNeurdeModel],
) -> None:
    trainer, model = _split_trainer
    targets = [horizon.input_time_index + r for r in horizon.relative]

    split = consecutive_map_of(
        trainer,
        model,
        input_time_index=horizon.input_time_index,
        target_time_index=targets,
    )

    steps = [horizon.relative[0] == 1] + [
        b - a == 1 for a, b in itertools.pairwise(horizon.relative)
    ]
    expected = [(flag, len(list(group))) for flag, group in itertools.groupby(steps)]
    if len(horizon.relative) == 1:
        expected = [(horizon.relative[0] <= 1, 1)]
    assert split == expected
    assert sum(length for _, length in split) == len(targets)


@pytest.fixture(scope="module")
def _split_trainer(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[TrainerClass, DistributedNeurdeModel]:
    return trainer_for("testing/minimal", tmp_path=tmp_path_factory.mktemp("split"))


def test_the_split_is_recomputed_for_each_batch(tmp_path: Path) -> None:
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path)

    first = consecutive_map_of(
        trainer, model, input_time_index=0, target_time_index=[1, 2, 3]
    )
    second = consecutive_map_of(
        trainer, model, input_time_index=0, target_time_index=[4, 8]
    )

    assert first == [(True, 3)]
    assert second == [(False, 2)]


# ---- the dataset's spacing drives the gradient strategy -----------------------------


def test_a_dense_dataset_routes_to_one_consecutive_block(tmp_path: Path) -> None:
    trainer, model = trainer_for(
        "testing/minimal", task="train_solver", pred_length=3, tmp_path=tmp_path
    )
    batch = next(iter(trainer.train_loader))

    plan = plan_for_batch(trainer, model, batch)

    assert plan.consecutive_map == [(True, 3)]


def test_a_sparse_dataset_routes_to_a_spaced_block(tmp_path: Path) -> None:
    """With fewer targets than steps the dataset spaces them, and the trainer routes
    them to the non-consecutive strategy."""
    trainer, model = trainer_for(
        "testing/minimal",
        "task.train.dataset.n_targets=3",
        task="train_solver",
        pred_length=8,
        steps=40,
        tmp_path=tmp_path,
    )
    batch = next(iter(trainer.train_loader))

    plan = plan_for_batch(trainer, model, batch)

    assert any(not consecutive for consecutive, _ in plan.consecutive_map)
    assert sum(length for _, length in plan.consecutive_map) == 3


def test_micro_batch_size_caps_the_first_accumulation_batch(tmp_path: Path) -> None:
    trainer, model = trainer_for(
        "testing/minimal",
        "launch.train_micro_batch_size=3",
        tmp_path=tmp_path,
        batch_size=12,
    )
    batch = next(iter(trainer.train_loader))

    plan = plan_for_batch(trainer, model, batch)

    assert plan.accum_batch_size == 3
    assert plan.n_accum_steps == 4


# ---- memory accounting ---------------------------------------------------------------


def test_the_first_measurement_sets_the_memory_unit_directly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path)
    device_memory(monkeypatch, used=2.0, free=1.0)

    unit = record_forward_memory(
        trainer, model, mem_init=0.0, batch_size=4, n_forecasts=8
    )

    assert unit == pytest.approx(2.0 / (8 * 4))


def test_later_measurements_average_with_momentum_one_half(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path)
    trainer.accumulation.forward_mem_unit = 0.1
    device_memory(monkeypatch, used=4.0, free=1.0)

    unit = record_forward_memory(
        trainer, model, mem_init=0.0, batch_size=4, n_forecasts=8
    )

    assert unit == pytest.approx(0.5 * 0.1 + 0.5 * 4.0 / (8 * 4))


def test_a_step_that_used_no_memory_has_a_zero_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path)
    device_memory(monkeypatch, used=1.0, free=1.0)

    unit = record_forward_memory(
        trainer, model, mem_init=1.0, batch_size=4, n_forecasts=8
    )

    assert unit == 0.0


def test_the_first_batch_sizes_gradient_evaluations_by_the_horizon(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for(
        "testing/minimal", task="train_solver", pred_length=3, tmp_path=tmp_path
    )
    trainer.train_state.pred_length = 10

    plan = plan_accumulation(
        trainer,
        model,
        input_time_index=0,
        target_time_index=[1, 2, 3, 4, 5],
        batch_size=4,
    )

    assert plan.max_grad_evals == 10


@pytest.mark.parametrize(
    ("batch_size", "unit", "free", "accum_batch", "n_accum", "max_evals"),
    [
        pytest.param(8, 1e6, 1.0, 1, 8, 1, id="huge-unit-clamps-to-one-sample"),
        pytest.param(8, 1e-12, 100.0, 8, 1, None, id="tiny-unit-takes-the-whole-batch"),
        pytest.param(4, 1e6, 0.001, None, None, 1, id="starved-device-evaluates-once"),
        pytest.param(
            2, 1e-30, 1e30, None, None, 10_000_000, id="evaluations-are-capped"
        ),
    ],
)
def test_the_memory_budget_divides_a_batch_and_bounds_the_gradient_evaluations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
    unit: float,
    free: float,
    accum_batch: int | None,
    n_accum: int | None,
    max_evals: int | None,
) -> None:
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path)
    trainer.accumulation.forward_mem_unit = unit
    trainer.accumulation.memory_scale = 0.65
    device_memory(monkeypatch, used=0.0, free=free)

    plan = plan_accumulation(
        trainer,
        model,
        input_time_index=0,
        target_time_index=[1, 2],
        batch_size=batch_size,
    )

    if accum_batch is not None:
        assert plan.accum_batch_size == accum_batch
    if n_accum is not None:
        assert plan.n_accum_steps == n_accum
    if max_evals is not None:
        assert plan.max_grad_evals == max_evals


def test_the_longest_consecutive_run_sets_the_memory_per_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Targets [1, 5, 6, 7, 8] split (True,1), (False,1), (True,3): a prediction costs
    three steps' memory, so 6.5 GiB free holds two samples of four, not four."""
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path)
    trainer.accumulation.forward_mem_unit = 1.0
    trainer.accumulation.memory_scale = 0.65
    device_memory(monkeypatch, used=0.0, free=10.0)

    plan = plan_accumulation(
        trainer,
        model,
        input_time_index=0,
        target_time_index=[1, 5, 6, 7, 8],
        batch_size=4,
    )

    assert plan.consecutive_map == [(True, 1), (False, 1), (True, 3)]
    assert plan.accum_batch_size == 2
    assert plan.n_accum_steps == 2


@pytest.mark.property
@given(budget=st_k.memory_budgets())
def test_micro_batches_always_cover_the_batch_within_its_size(
    budget: st_k.MemoryBudget,
    _split_trainer: tuple[TrainerClass, DistributedNeurdeModel],
) -> None:
    trainer, model = _split_trainer
    trainer.accumulation.forward_mem_unit = budget.forward_mem_unit
    trainer.accumulation.memory_scale = 0.65
    with pytest.MonkeyPatch.context() as monkeypatch:
        device_memory(monkeypatch, used=0.0, free=budget.free_memory)
        plan = plan_accumulation(
            trainer,
            model,
            input_time_index=0,
            target_time_index=[1, 2],
            batch_size=budget.batch_size,
        )

    assert 1 <= plan.accum_batch_size <= budget.batch_size
    assert plan.n_accum_steps * plan.accum_batch_size >= budget.batch_size
    assert plan.max_grad_evals >= 1
    assert math.isfinite(plan.max_grad_evals)


def test_a_reset_forgets_the_measured_memory_and_sizes_evaluations_by_the_horizon(
    tmp_path: Path,
) -> None:
    trainer, _ = trainer_for("testing/minimal", tmp_path=tmp_path)
    trainer.accumulation.forward_mem_unit = 0.25

    trainer.accumulation.reset(7)

    assert trainer.accumulation.forward_mem_unit is None
    assert trainer.accumulation.max_grad_evals == 7
