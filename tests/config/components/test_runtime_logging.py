# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The ``runtime_logging`` config and its rollout readers
(`neurde/config/components/runtime_logging.py`)."""

from __future__ import annotations

import pydantic
import pytest
import torch
from neurde.config.components.runtime_logging import (
    DEFAULT_RUNTIME_LOG_EVERY_N,
    RuntimeLoggingConfig,
    parse_runtime_log_every_n,
    resolve_rollout_logging,
    rollout_logging_enabled,
)
from neurde.logging import NeurdeProcessLog

CPU = torch.device("cpu")
CUDA = torch.device("cuda")


def test_the_default_cadence_applies_when_the_case_states_none() -> None:
    params = resolve_rollout_logging(
        runtime_log_cfg=RuntimeLoggingConfig(),
        suppress_rollout_logs=False,
        logger=NeurdeProcessLog.null("neurde.tests"),
        device=CPU,
    )

    assert params.runtime_log_enabled is True
    assert params.io_progress_every_n == DEFAULT_RUNTIME_LOG_EVERY_N
    assert params.io_stats_every_n == DEFAULT_RUNTIME_LOG_EVERY_N


@pytest.mark.parametrize(
    ("device", "perf_sync"), [(CUDA, 25), (CPU, 0)], ids=("cuda", "cpu")
)
def test_the_configured_cadence_drives_io_stats_and_gpu_perf_sync(
    device: torch.device, perf_sync: int
) -> None:
    params = resolve_rollout_logging(
        runtime_log_cfg=RuntimeLoggingConfig(every_n=25),
        suppress_rollout_logs=False,
        logger=NeurdeProcessLog.null("neurde.tests"),
        device=device,
    )

    assert params.io_progress_every_n == 25
    assert params.io_stats_every_n == 25
    assert params.perf_sync_every_n == perf_sync


def test_a_run_without_a_logger_does_not_log() -> None:
    params = resolve_rollout_logging(
        runtime_log_cfg=RuntimeLoggingConfig(),
        suppress_rollout_logs=False,
        logger=None,
        device=CPU,
    )

    assert params.runtime_log_enabled is False
    assert params.io_progress_every_n == 0


def test_a_zero_cadence_silences_the_rollout_logs() -> None:
    params = resolve_rollout_logging(
        runtime_log_cfg=RuntimeLoggingConfig(every_n=0),
        suppress_rollout_logs=False,
        logger=NeurdeProcessLog.null("neurde.tests"),
        device=CPU,
    )

    assert params.runtime_log_enabled is False
    assert params.io_progress_every_n == 0
    assert params.io_stats_every_n == 0


def test_runtime_logging_refuses_a_field_it_does_not_define() -> None:
    with pytest.raises(pydantic.ValidationError):
        RuntimeLoggingConfig.model_validate({"enabled": True})


@pytest.mark.parametrize(
    ("every_n", "parsed"),
    [(None, DEFAULT_RUNTIME_LOG_EVERY_N), (25, 25), (0, 0), (-3, 0)],
    ids=["unset takes the default", "positive", "zero", "negative clamps to zero"],
)
def test_the_runtime_log_cadence_is_clamped_at_zero(
    every_n: int | None, parsed: int
) -> None:
    cfg = (
        RuntimeLoggingConfig()
        if every_n is None
        else RuntimeLoggingConfig(every_n=every_n)
    )

    assert parse_runtime_log_every_n(cfg) == parsed


def test_rollout_logging_enabled_requires_positive_every_n() -> None:
    assert rollout_logging_enabled(
        every_n=500,
        suppress_rollout_logs=False,
        logger=NeurdeProcessLog.null("neurde.tests"),
    )
    assert not rollout_logging_enabled(
        every_n=0,
        suppress_rollout_logs=False,
        logger=NeurdeProcessLog.null("neurde.tests"),
    )
    assert not rollout_logging_enabled(
        every_n=500,
        suppress_rollout_logs=True,
        logger=NeurdeProcessLog.null("neurde.tests"),
    )
    assert not rollout_logging_enabled(
        every_n=500,
        suppress_rollout_logs=False,
        logger=None,
    )


def test_resolve_rollout_logging_training_suppressed() -> None:
    resolved = resolve_rollout_logging(
        runtime_log_cfg=RuntimeLoggingConfig(every_n=500),
        suppress_rollout_logs=True,
        logger=NeurdeProcessLog.null("neurde.tests"),
        device=torch.device("cpu"),
    )
    assert resolved.runtime_log_enabled is False
    assert resolved.every_n == 0
    assert resolved.io_stats_every_n == 0
