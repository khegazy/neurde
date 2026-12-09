# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""How a coarse-graining run sorts its datasets: `neurde/data/coarse_graining/classify.py`."""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.data.coarse_graining.classify import DatasetMetaData, build_dataset_plan
from neurde.data.coarse_graining.config import CoarseGrainConfig
from tests.support.rollout_files import written_rollout


@pytest.fixture(scope="module")
def config(tmp_path_factory: pytest.TempPathFactory) -> CoarseGrainConfig:
    """A 2D coarse-graining config over a real two-step rollout."""
    input_file = written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[8,8]",
        tmp_path=tmp_path_factory.mktemp("cg_classify"),
        steps=2,
    )
    return CoarseGrainConfig.model_validate(
        {
            "input_file": str(input_file),
            "output_dir": str(Path(input_file).parent),
            "targets_spatial": [4, 4],
        }
    )


def test_an_input_without_a_spatial_dataset_is_refused_with_a_message(
    config: CoarseGrainConfig,
) -> None:
    """Only a constant image is left once the plan sets it aside: the plan says so."""
    constant = DatasetMetaData(
        name="fields/mask", shape=(1, 1, 2, 1, 1), dtype="float64", ndim=5
    )

    with pytest.raises(ValueError, match="No spatial dataset remains"):
        build_dataset_plan(config, {constant.name: constant})
