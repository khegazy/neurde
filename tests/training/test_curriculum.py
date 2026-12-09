# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Prediction-length curricula: `neurde/training/curriculum.py`."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from hypothesis import given
from neurde.config.components.training import CurriculumConfig
from neurde.logging import NeurdeProcessLog
from neurde.training.curriculum import (
    CURRICULUM_REGISTRY,
    Curriculum,
    ExplicitCurriculum,
    NullCurriculum,
    build_curriculum,
    register_curriculum,
)
from tests.support import strategies as st_k

LOGGER = NeurdeProcessLog.null("neurde.tests")


def _explicit(
    pred_lengths: list[int], n_epochs: list[int], patience: int | None = None
) -> ExplicitCurriculum:
    curriculum = build_curriculum(
        CurriculumConfig(
            type="explicit",
            pred_lengths=pred_lengths,
            N_epochs=n_epochs,
            patience=patience,
        ),
        logger=LOGGER,
    )
    assert isinstance(curriculum, ExplicitCurriculum)
    return curriculum


def test_no_curriculum_config_follows_the_dataset_horizon() -> None:
    curriculum = build_curriculum(None, logger=LOGGER, default_pred_length=3)

    assert isinstance(curriculum, NullCurriculum)
    assert curriculum.pred_length == 3


def test_explicit_starts_at_the_first_horizon() -> None:
    curriculum = _explicit([1, 5, 10], [3, 3])

    update = curriculum.bootstrap(epoch=0, dataset_pred_length=1)

    assert update is not None
    assert update.pred_length == 1
    assert curriculum.state_dict()["pred_length"] == 1


def test_explicit_advances_once_its_epoch_budget_is_spent() -> None:
    curriculum = _explicit([1, 5, 10], [2, 2])
    curriculum.bootstrap(epoch=0, dataset_pred_length=1)

    held = curriculum.on_epoch_end(epoch=1, valid_loss=None, valid_loader_pred_length=1)
    update = curriculum.on_epoch_end(
        epoch=2, valid_loss=None, valid_loader_pred_length=1
    )

    assert held is None
    assert curriculum.pred_length == 5
    assert update is not None
    assert update.pred_length == 5


def test_explicit_runs_each_stage_for_exactly_its_epochs() -> None:
    curriculum = _explicit([1, 5, 10], [2, 2, 2])
    curriculum.bootstrap(epoch=0, dataset_pred_length=1)
    horizons = []

    for epoch in range(6):
        horizons.append(curriculum.pred_length)
        curriculum.on_epoch_end(
            epoch=epoch, valid_loss=None, valid_loader_pred_length=1
        )

    assert horizons == [1, 1, 5, 5, 10, 10]


def test_a_saved_state_is_not_changed_by_the_epochs_that_follow() -> None:
    curriculum = _explicit([1, 5, 10], [1, 1, 1])
    curriculum.bootstrap(epoch=0, dataset_pred_length=1)
    saved = curriculum.state_dict()

    curriculum.on_epoch_end(epoch=0, valid_loss=None, valid_loader_pred_length=1)

    assert saved["pred_lengths"] == [1, 5, 10]
    assert saved["pred_length"] == 1


def test_explicit_patience_forces_the_next_stage() -> None:
    curriculum = _explicit([1, 5], [10], patience=1)
    curriculum.bootstrap(epoch=0, dataset_pred_length=1)

    curriculum.on_epoch_end(epoch=0, valid_loss=1.0, valid_loader_pred_length=1)
    update = curriculum.on_epoch_end(
        epoch=1, valid_loss=2.0, valid_loader_pred_length=1
    )

    assert update is not None
    assert update.pred_length == 5


@pytest.mark.property
@given(table=st_k.curriculum_stage_tables())
def test_explicit_stages_run_in_order_and_cover_every_horizon(
    table: st_k.StageTable,
) -> None:
    """Over the whole budget the horizon never shrinks, passes through every stage once
    and ends on the last."""
    curriculum = _explicit(table.pred_lengths, table.n_epochs)
    curriculum.bootstrap(epoch=0, dataset_pred_length=table.pred_lengths[0])
    seen = [curriculum.pred_length]

    for epoch in range(sum(table.n_epochs) + 1):
        curriculum.on_epoch_end(
            epoch=epoch,
            valid_loss=None,
            valid_loader_pred_length=curriculum.pred_length,
        )
        seen.append(curriculum.pred_length)

    assert seen == sorted(seen)
    assert list(dict.fromkeys(seen)) == table.pred_lengths


def test_a_restored_state_resumes_the_saved_stage() -> None:
    first = _explicit([1, 5, 10], [1, 1])
    first.bootstrap(epoch=0, dataset_pred_length=1)
    for epoch in range(1):
        first.on_epoch_end(epoch=epoch, valid_loss=None, valid_loader_pred_length=1)
    resumed = _explicit([1, 5, 10], [1, 1])

    resumed.load_state_dict(first.state_dict())
    update = resumed.bootstrap(epoch=1, dataset_pred_length=1)

    assert update is not None
    assert update.pred_length == first.pred_length == 5


def test_an_unknown_curriculum_type_is_refused() -> None:
    with pytest.raises(ValueError, match="Unknown curriculum type"):
        build_curriculum(
            CurriculumConfig(type="nope", pred_lengths=[1], N_epochs=[1]),
            logger=LOGGER,
        )


def test_the_built_in_curriculum_is_registered_as_explicit() -> None:
    assert CURRICULUM_REGISTRY["explicit"] is ExplicitCurriculum


def test_an_unknown_curriculum_type_lists_the_registered_ones() -> None:
    with pytest.raises(ValueError, match="explicit"):
        build_curriculum(
            CurriculumConfig(type="nope", pred_lengths=[1], N_epochs=[1]),
            logger=LOGGER,
        )


class ConstantCurriculum(Curriculum):
    """A plugin-style curriculum that holds the first horizon of its config."""

    def __init__(self, config: CurriculumConfig, *, logger: NeurdeProcessLog) -> None:
        del logger
        self._horizon = config.pred_lengths[0]

    @property
    def pred_length(self) -> int:
        return self._horizon

    def state_dict(self) -> dict[str, int]:
        return {}

    def load_state_dict(self, state: object) -> None:
        del state

    def bootstrap(self, *, epoch: int, dataset_pred_length: int) -> None:
        del epoch, dataset_pred_length

    def on_epoch_end(
        self, *, epoch: int, valid_loss: float | None, valid_loader_pred_length: int
    ) -> None:
        del epoch, valid_loss, valid_loader_pred_length


@pytest.fixture
def constant_curriculum() -> Iterator[None]:
    register_curriculum("constant_for_test")(ConstantCurriculum)
    yield
    del CURRICULUM_REGISTRY["constant_for_test"]


@pytest.mark.usefixtures("constant_curriculum")
def test_a_registered_curriculum_is_what_a_config_names() -> None:
    curriculum = build_curriculum(
        CurriculumConfig(type="constant_for_test", pred_lengths=[7], N_epochs=[1]),
        logger=LOGGER,
    )

    assert isinstance(curriculum, ConstantCurriculum)
    assert curriculum.pred_length == 7


def test_a_second_registration_of_the_same_class_is_accepted() -> None:
    register_curriculum("explicit")(ExplicitCurriculum)

    assert CURRICULUM_REGISTRY["explicit"] is ExplicitCurriculum


def test_a_name_that_another_class_holds_is_refused() -> None:
    with pytest.raises(ValueError, match="explicit"):
        register_curriculum("explicit")(ConstantCurriculum)


def test_a_curriculum_class_must_extend_the_curriculum_interface() -> None:
    class NotACurriculum:
        def __init__(self, config: CurriculumConfig, *, logger: object) -> None: ...

    with pytest.raises(TypeError, match="Curriculum"):
        register_curriculum("not_a_curriculum")(NotACurriculum)  # ty: ignore[invalid-argument-type]
    assert "not_a_curriculum" not in CURRICULUM_REGISTRY
