# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""A real periodic-flow rollout for the diagnostics tests, written once."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.support.rollout_files import written_rollout


@pytest.fixture(scope="session")
def periodic_rollout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 16 x 16 Taylor-Green vortex rollout of three frames: a flow with energy."""
    return written_rollout(
        "taylor_green_vortex/Re-50k_Ma-1en1",
        "case.discretization.spatial.grid=[16,16]",
        tmp_path=tmp_path_factory.mktemp("periodic"),
        steps=3,
    )


@pytest.fixture(scope="session")
def thinned_periodic_rollout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The same flow for nine steps with every fourth recorded: the other slots stay
    at the fill value."""
    return written_rollout(
        "taylor_green_vortex/Re-50k_Ma-1en1",
        "case.discretization.spatial.grid=[16,16]",
        tmp_path=tmp_path_factory.mktemp("periodic_thinned"),
        steps=9,
        io={"save_every_n": 4},
    )
