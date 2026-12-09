# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The coarse-graining config: `neurde/data/coarse_graining/config.py`.

What it validates, the paths it derives (flat and ``tiers/<N>`` layouts) and that it
parses back from the YAML it was written as. The input is a real rollout.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from hypothesis import given
from neurde.data.coarse_graining.config import CoarseGrainConfig, load_config
from neurde.fields import RolloutAxes
from tests.support import strategies as st_k
from tests.support.rollout_files import rollout_copy, written_rollout


@pytest.fixture(scope="module")
def input_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A real two-step rollout of a small periodic box, in its simulation directory."""
    return written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[8,8]",
        tmp_path=tmp_path_factory.mktemp("cg_input"),
        steps=2,
    )


@pytest.fixture(scope="module")
def yaml_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("cg_yaml")


@pytest.mark.property
@given(settings=st_k.coarse_grain_settings())
def test_a_config_parses_back_from_the_yaml_it_was_written_as(
    settings: dict[str, Any], input_file: Path, yaml_dir: Path
) -> None:
    raw = {"input_file": str(input_file), "output_dir": str(yaml_dir), **settings}
    config_file = yaml_dir / "config.yml"
    config_file.write_text(yaml.dump(raw))

    loaded = load_config(config_file)

    assert loaded.config_path == config_file
    assert loaded.model_copy(update={"config_path": None}) == (
        CoarseGrainConfig.model_validate(raw)
    )
    assert loaded.ignore_datasets == settings["ignore_datasets"]
    assert loaded.targets_spatial == settings["targets_spatial"]
    assert loaded.rollout_axes == RolloutAxes(len(settings["targets_spatial"]))


@pytest.mark.parametrize("depth", [-1, 2, 8])
def test_an_async_queue_depth_of_minus_one_or_at_least_two_is_accepted(
    input_file: Path, tmp_path: Path, depth: int
) -> None:
    config = CoarseGrainConfig(
        input_file=input_file,
        output_dir=tmp_path / "out",
        io={"async_queue_depth": depth},
    )

    assert config.io.async_queue_depth == depth


@pytest.mark.parametrize("depth", [0, 1, -2])
def test_an_async_queue_depth_below_two_other_than_minus_one_is_refused(
    input_file: Path, tmp_path: Path, depth: int
) -> None:
    with pytest.raises(ValueError, match="async_queue_depth"):
        CoarseGrainConfig(
            input_file=input_file,
            output_dir=tmp_path / "out",
            io={"async_queue_depth": depth},
        )


def test_io_fields_cannot_be_given_at_the_top_level(
    input_file: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="compression"):
        CoarseGrainConfig.model_validate(
            {
                "input_file": input_file,
                "output_dir": tmp_path / "out",
                "compression": "gzip",
            }
        )


def test_the_adios2_backend_writes_a_bp_stream(
    input_file: Path, tmp_path: Path
) -> None:
    config = CoarseGrainConfig(
        input_file=input_file,
        output_dir=tmp_path / "out",
        io={"backend": "adios2"},
    )

    assert config.output_file_path.suffix == ".bp"


@pytest.mark.parametrize(
    ("targets", "x_axes"), [([128, 128], (3, 4)), ([64, 64, 64], (3, 4, 5))]
)
def test_the_rollout_axes_follow_the_rank_of_the_targets(
    input_file: Path, tmp_path: Path, targets: list[int], x_axes: tuple[int, ...]
) -> None:
    axes = CoarseGrainConfig(
        input_file=input_file, output_dir=tmp_path / "out", targets_spatial=targets
    ).rollout_axes

    assert axes == RolloutAxes(len(targets))
    assert (axes.B, axes.C, axes.T) == (0, 1, 2)
    assert axes.X == x_axes


def test_a_rollout_needs_at_least_one_spatial_axis() -> None:
    with pytest.raises(ValueError, match="spatial_ndim"):
        RolloutAxes(0)


@pytest.mark.parametrize(
    ("input_stem", "targets", "expected_tag"),
    [
        (
            "D2Q9_shape-512-512_T-20000_H-abc",
            [128, 128],
            "D2Q9_shape-512-512_T-20000_H-abc_coarse-128-128",
        ),
        (
            "D2Q9_shape-512-512_T-20000_H-abc_coarse-32-32",
            [16, 16],
            "D2Q9_shape-512-512_T-20000_H-abc_coarse-16-16",
        ),
        (
            "A_coarse-128-128_coarse-64-64",
            [32, 32],
            "A_coarse-128-128_coarse-32-32",
        ),
    ],
    ids=["fresh-input", "coarse-input", "twice-coarse-input"],
)
def test_the_output_tag_replaces_the_last_coarse_suffix(
    tmp_path: Path, input_stem: str, targets: list[int], expected_tag: str
) -> None:
    named = tmp_path / f"{input_stem}.h5"
    named.write_bytes(b"")

    config = CoarseGrainConfig(
        input_file=named,
        output_dir=tmp_path / "out",
        targets_spatial=targets,
        temporal_factor=1,
    )

    assert config.output_file_tag == expected_tag


# ---- where the output goes -----------------------------------------------------------


def test_the_auto_layout_inside_a_simulation_writes_to_its_tier(
    input_file: Path, tmp_path: Path
) -> None:
    simulation = input_file.parents[2]

    config = CoarseGrainConfig(
        input_file=input_file,
        output_dir=simulation,
        targets_spatial=[4, 4],
        tier_layout="auto",
    )

    assert config.use_tier_layout
    assert config.resolved_simulation_dir == simulation.resolve()
    assert config.output_file_path == simulation / "tiers" / "4" / "rollout.h5"
    assert config.shards_dir == simulation / "tiers" / "4" / "_shards"


def test_the_flat_layout_writes_the_tagged_file_into_the_output_dir(
    input_file: Path, tmp_path: Path
) -> None:
    config = CoarseGrainConfig(
        input_file=input_file,
        output_dir=tmp_path,
        targets_spatial=[4, 4],
        tier_layout="flat",
    )

    assert not config.use_tier_layout
    assert config.output_file_path == tmp_path.resolve() / "rollout_coarse-4-4.h5"


def test_the_tier_layout_needs_a_simulation_directory(
    input_file: Path, tmp_path: Path
) -> None:
    orphan = rollout_copy(input_file, tmp_path / "orphan.h5")

    with pytest.raises(ValueError, match="tier_layout='tiers'"):
        CoarseGrainConfig(
            input_file=orphan, output_dir=tmp_path / "out", tier_layout="tiers"
        )


def test_the_auto_layout_outside_a_simulation_falls_back_to_flat(
    input_file: Path, tmp_path: Path
) -> None:
    orphan = rollout_copy(input_file, tmp_path / "orphan.h5")

    config = CoarseGrainConfig(
        input_file=orphan,
        output_dir=tmp_path / "out",
        targets_spatial=[4, 4],
        tier_layout="auto",
    )

    assert not config.use_tier_layout
    assert config.output_file_path.name == "orphan_coarse-4-4.h5"
