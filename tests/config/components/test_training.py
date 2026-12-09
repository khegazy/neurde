# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The gradient clipping config: `neurde/config/components/training.py`."""

from __future__ import annotations

import pytest
from neurde.config.components.training import GradientClippingConfig, SchedulerConfig
from pydantic import ValidationError


def test_a_zscore_clip_needs_a_clip_option() -> None:
    with pytest.raises(ValidationError, match="needs a clip_option"):
        GradientClippingConfig(mode="zscore", clip_option=None)


def test_a_percentile_clip_has_no_clip_option() -> None:
    config = GradientClippingConfig(mode="percentile", clip_option="mean")

    assert config.clip_option is None


@pytest.mark.parametrize(
    "field, value",
    [("mode", "median"), ("clip_option", "max"), ("mode", "ZScore")],
)
def test_an_unknown_mode_or_clip_option_is_refused(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        GradientClippingConfig.model_validate({field: value})


@pytest.mark.parametrize("field", ["cooldown_from_epoch", "cooldown_to_epoch"])
def test_a_cooldown_epoch_is_an_integer_and_takes_no_auto(field: str) -> None:
    """Only the step fields take `auto`: the scheduler turns an epoch into a step."""
    assert SchedulerConfig.model_validate({"type": "cooldown", field: 3})
    with pytest.raises(ValidationError, match=field):
        SchedulerConfig.model_validate({"type": "cooldown", field: "auto"})


@pytest.mark.parametrize(
    "steps, epochs",
    [
        ("cooldown_from_step", "cooldown_from_epoch"),
        ("cooldown_to_step", "cooldown_to_epoch"),
        ("cooldown_steps", "cooldown_epochs"),
    ],
)
def test_a_cooldown_bound_is_set_in_steps_or_in_epochs_and_not_both(
    steps: str, epochs: str
) -> None:
    with pytest.raises(ValidationError, match=epochs):
        SchedulerConfig.model_validate({"type": "cooldown", steps: 10, epochs: 2})


def test_a_cooldown_step_takes_auto_and_no_other_string() -> None:
    assert SchedulerConfig.model_validate(
        {"type": "cooldown", "cooldown_from_step": "auto"}
    )
    with pytest.raises(ValidationError, match="cooldown_from_step"):
        SchedulerConfig.model_validate(
            {"type": "cooldown", "cooldown_from_step": "soon"}
        )
