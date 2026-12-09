# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Fixtures for the visualization tests: real rollouts, written once.

Every rollout is what the production driver leaves on disk (`written_rollout`) for a small
case, three steps long; the readers and renderers under test only read them. A test that
edits a file copies it first (`tests.support.rollout_files.rollout_copy`).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.support.rollout_files import written_rollout

STEPS = 3


@pytest.fixture(scope="session")
def sod_1d(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A one-dimensional Sod rollout (grid 64); the case has an analytic reference."""
    return written_rollout(
        "sod/lbm_1d",
        "case.discretization.spatial.grid=[64]",
        tmp_path=tmp_path_factory.mktemp("sod_1d"),
        steps=STEPS,
    )


@pytest.fixture(scope="session")
def sod_strip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A Sod rollout stored as a 32 x 4 strip that declares ``dimension: 1``."""
    return written_rollout(
        "sod/subsonic",
        "case.discretization.spatial.grid=[32,4]",
        tmp_path=tmp_path_factory.mktemp("sod_strip"),
        steps=STEPS,
    )


@pytest.fixture(scope="session")
def lbm_2d(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 6 x 4 two-dimensional LBM rollout: density, velocity, momentum, temperature,
    pressure."""
    return written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[6,4]",
        tmp_path=tmp_path_factory.mktemp("lbm_2d"),
        steps=STEPS,
    )


@pytest.fixture(scope="session")
def lbm_2d_thinned(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The 6 x 4 LBM case run for ten steps with every fourth recorded: steps 1, 4, 8, 10,
    and the other slots left at the fill value."""
    return written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[6,4]",
        tmp_path=tmp_path_factory.mktemp("lbm_2d_thinned"),
        steps=10,
        io={"save_every_n": 4},
    )


@pytest.fixture(scope="session")
def swe_2d(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 6 x 4 shallow-water rollout: ``height`` instead of density, no pressure."""
    return written_rollout(
        "testing/minimal_swe",
        "case.discretization.spatial.grid=[6,4]",
        tmp_path=tmp_path_factory.mktemp("swe_2d"),
        steps=STEPS,
    )


@pytest.fixture(scope="session")
def mhd_2d(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 6 x 4 MHD rollout: a ``magnetic_field`` beside density and velocity."""
    return written_rollout(
        "testing/minimal_mhd",
        "case.discretization.spatial.grid=[6,4]",
        tmp_path=tmp_path_factory.mktemp("mhd_2d"),
        steps=STEPS,
    )


@pytest.fixture(scope="session")
def cylinder_2d(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 20 x 10 flow past a cylinder: a rollout whose recording carries boundary
    overlays (an inlet and an outlet)."""
    return written_rollout(
        "flow_around_objects/cylinder",
        "case.discretization.spatial.grid=[20,10]",
        tmp_path=tmp_path_factory.mktemp("cylinder_2d"),
        steps=2,
    )


@pytest.fixture(scope="session")
def acoustic_2d(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 450 x 450 homogeneous acoustic rollout (the case's own source, at (400, 400),
    needs a grid that reaches it): the case has a 2-D analytic field reference
    (``simulations/acoustic/reference.py``), which re-reads the case's own YAML, so the
    grid is overridden and the source is not."""
    return written_rollout(
        "acoustic/xia-homogeneous",
        "case.discretization.spatial.grid=[450,450]",
        "case.boundary_conditions.x.low.absorbing.width=30",
        "case.boundary_conditions.x.high.absorbing.width=30",
        "case.boundary_conditions.y.low.absorbing.width=30",
        "case.boundary_conditions.y.high.absorbing.width=30",
        tmp_path=tmp_path_factory.mktemp("acoustic_2d"),
        steps=20,
    )
