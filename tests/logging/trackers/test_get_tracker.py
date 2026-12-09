# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.logging.trackers.get_tracker`: the backend names it accepts."""

from __future__ import annotations

import pytest
from neurde.logging.trackers import NullTracker, get_tracker
from omegaconf import OmegaConf


def test_the_none_backend_gives_a_tracker_that_records_nothing() -> None:
    config = OmegaConf.create({})

    tracker = get_tracker("none", config, config)

    assert isinstance(tracker, NullTracker)


@pytest.mark.parametrize("backend", ["", "tensorboard"])
def test_a_backend_that_is_not_listed_is_refused_with_the_listed_names(
    backend: str,
) -> None:
    config = OmegaConf.create({})

    with pytest.raises(ValueError, match="'wandb', 'mlflow', 'none'"):
        get_tracker(backend, config, config)
