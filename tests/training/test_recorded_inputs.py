# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A model trained on its own refuses a rollout that lacks a field it must differentiate.

A collision has no grid when it trains alone, so the vorticity it reads must be in the
rollout. The trainer refuses the run when it opens the data, before the first batch.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.solver.lbm.collisions.common.learned_collision import LearnedCollision
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK
from tests.support.assertions import present
from tests.support.training import trainer_for

CASE = "testing/minimal_weakly"
VORTICITY_MODELS = (
    "entropic_deq",
    "entropic_deq_fneq",
    "entropic_deq_mlp",
    "entropic_mlp_fneq",
    "entropic_paper_entropy_root_deq",
)


@pytest.mark.parametrize("model", VORTICITY_MODELS)
def test_a_collision_that_reads_vorticity_is_refused_on_a_rollout_without_it(
    tmp_path: Path, model: str
) -> None:
    with pytest.raises(ValueError, match=r"reads \['vorticity'\].*output_variables"):
        trainer_for(CASE, f"model={model}", task="train_collision", tmp_path=tmp_path)


def test_the_refusal_names_the_component_and_the_case(tmp_path: Path) -> None:
    with pytest.raises(
        ValueError,
        match=r"collision model \(entropic, entropy_root_deq\).*minimal_weakly",
    ):
        trainer_for(
            CASE, "model=entropic_deq", task="train_collision", tmp_path=tmp_path
        )


def test_a_collision_that_reads_vorticity_trains_on_a_rollout_that_recorded_it(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for(
        CASE,
        "model=entropic_deq",
        "physics.output_variables=[vorticity]",
        task="train_collision",
        tmp_path=tmp_path,
    )
    assert isinstance(model, LearnedCollision)
    assert isinstance(model, EntropicBGK)
    trainer.train(model=model)
    assert present(model.feature_norm).is_fitted()


def test_a_collision_that_reads_no_derivative_trains_on_a_rollout_without_it(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for(
        CASE, "model=entropic_mlp", task="train_collision", tmp_path=tmp_path
    )
    trainer.train(model=model)
    assert isinstance(model, LearnedCollision)
    assert isinstance(model, EntropicBGK)
    assert present(model.feature_norm).is_fitted()
