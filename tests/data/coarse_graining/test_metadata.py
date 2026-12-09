# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The ``discretization`` a coarse file states
(`neurde/data/coarse_graining/metadata.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import pytest
from neurde.config.common.discretization import DiscretizationConfig
from neurde.data.coarse_graining.metadata import update_output_discretization_attr


def rewritten(
    tmp_path: Path, discretization: dict[str, object], grid: list[int], factor: int
) -> DiscretizationConfig:
    with h5py.File(tmp_path / "f.h5", "w") as f:
        f.attrs["discretization"] = json.dumps(discretization)
        update_output_discretization_attr(f, grid, factor)
        return DiscretizationConfig.model_validate(
            json.loads(f.attrs["discretization"])
        )


def test_a_lattice_rollout_becomes_a_lattice_of_unit_spacing(tmp_path: Path) -> None:
    out = rewritten(
        tmp_path,
        {
            "spatial": {"type": "provided", "grid": [16, 16], "resolution": 1.0},
            "temporal": {"type": "provided", "grid": 8, "resolution": 1.0},
        },
        [8, 8],
        2,
    )

    assert out.spatial.grid == [8, 8]
    assert out.spatial.resolution == 1.0
    assert out.spatial.length == [8.0, 8.0]
    assert out.temporal.grid == 4


def test_a_physical_rollout_keeps_its_domain_and_coarsens_its_resolution(
    tmp_path: Path,
) -> None:
    """Eight times coarser in space, ten in time, of a 8 x 4 cm box over 0.76 s."""
    out = rewritten(
        tmp_path,
        {
            "spatial": {
                "type": "provided",
                "grid": [2048, 1024],
                "resolution": 0.00390625,
                "length": [8.0, 4.0],
                "unit": "cm",
            },
            "temporal": {
                "type": "provided",
                "grid": 500,
                "resolution": 0.00152587890625,
                "length": 0.762939453125,
                "unit": "s",
            },
        },
        [256, 128],
        10,
    )

    assert out.spatial.grid == [256, 128]
    assert out.spatial.resolution == pytest.approx(0.03125)
    assert out.spatial.length == pytest.approx([8.0, 4.0])
    assert out.temporal.grid == 50
    assert out.temporal.resolution == pytest.approx(0.0152587890625)
    assert out.temporal.length == pytest.approx(0.762939453125)


def test_a_different_factor_per_axis_is_refused_for_a_physical_rollout(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="different factor"):
        rewritten(
            tmp_path,
            {"spatial": {"type": "provided", "grid": [64, 64], "resolution": 0.5}},
            [32, 16],
            1,
        )
