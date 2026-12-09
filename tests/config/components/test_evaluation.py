# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.config.components.evaluation`: the forecast config's diagnostics list."""

from __future__ import annotations

import pytest
from neurde.config.components.evaluation import ForecastConfig, ForecastTimesConfig


def test_forecast_config_accepts_unknown_diagnostic_names() -> None:
    """Unknown names are valid at config-load and only fail at runtime: the schema
    is decoupled from the diagnostics registry on purpose."""
    cfg = ForecastConfig(
        times=[ForecastTimesConfig(start=[0], pred_lengths=[1])],
        diagnostics=["kinetic_energy", "made_up_name"],
    )

    assert cfg.diagnostics == ["kinetic_energy", "made_up_name"]


def test_a_forecast_with_no_windows_is_refused() -> None:
    with pytest.raises(ValueError, match="times"):
        ForecastConfig.model_validate({"diagnostics": ["kinetic_energy"]})
