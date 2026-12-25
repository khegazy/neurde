# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.io.dataset.index`: the physics each simulation directory of a case holds."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import yaml
from neurde.io.dataset.index import (
    INDEX_FILENAME,
    case_directories,
    main,
    write_index,
    write_indices,
)
from neurde.io.dataset.manifest import publish_slot


def _dataset(
    case_dir: Path,
    key: str,
    *,
    reynolds: int,
    grid: list[int],
    steps: int,
    tiers: tuple[str, ...] = (),
    extra: dict[str, Any] | None = None,
) -> Path:
    directory = case_dir / key
    case = {
        "id": "shear_layer",
        "physics": {"parameters": {"reynolds": reynolds, "mach": 0.1}},
        "discretization": {
            "spatial": {"grid": grid, "resolution": 1},
            "temporal": {"grid": steps, "resolution": 1},
        },
        "collision": {"type": "entropic_bgk"},
        "units": "lattice",
        **(extra or {}),
    }
    directory.mkdir(parents=True)
    (directory / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "simulation_name": "g/c",
                "simulation": case,
                "precision": {"dtype": "float64"},
            }
        )
    )
    for tier in ("full", *tiers):
        rollout = directory / "tiers" / tier / "rollout.h5"
        rollout.parent.mkdir(parents=True)
        rollout.touch()
        publish_slot(directory, tier)
    return directory


def _read(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def test_each_dataset_is_a_row_naming_its_physics_grid_and_tiers(
    tmp_path: Path,
) -> None:
    _dataset(
        tmp_path,
        "3d31ee",
        reynolds=50000,
        grid=[512, 512],
        steps=20000,
        tiers=("256", "64"),
    )
    _dataset(tmp_path, "a91c07", reynolds=100000, grid=[384, 384], steps=15000)

    path = write_index(tmp_path)

    assert path == tmp_path / INDEX_FILENAME
    rows = _read(path)
    assert [r["identity_key"] for r in rows] == ["3d31ee", "a91c07"]
    first, second = rows
    assert first["physics.parameters.reynolds"] == "50000"
    assert first["discretization.spatial.grid"] == "512x512"
    assert first["discretization.temporal.grid"] == "20000"
    assert (first["collision.type"], first["dtype"]) == ("entropic_bgk", "float64")
    assert (first["tiers"], second["tiers"]) == ("full 64 256", "full")
    assert (first["complete"], second["complete"]) == ("yes", "yes")


def test_a_leaf_is_listed_when_the_datasets_differ_in_it_and_not_otherwise(
    tmp_path: Path,
) -> None:
    _dataset(
        tmp_path, "aaaaaa", reynolds=1, grid=[8, 8], steps=2, extra={"features": ["a"]}
    )
    _dataset(
        tmp_path, "bbbbbb", reynolds=1, grid=[8, 8], steps=2, extra={"features": ["b"]}
    )

    [first, second] = _read(write_index(tmp_path) or Path())

    assert (first["features"], second["features"]) == ("a", "b")
    assert "units" not in first
    assert "physics.parameters.mach" in first


def test_a_directory_without_a_config_is_not_a_dataset_and_none_means_no_index(
    tmp_path: Path,
) -> None:
    (tmp_path / "stray").mkdir()
    assert write_index(tmp_path) is None
    assert not (tmp_path / INDEX_FILENAME).exists()

    _dataset(tmp_path, "aaaaaa", reynolds=1, grid=[8, 8], steps=2)
    assert [r["identity_key"] for r in _read(write_index(tmp_path) or Path())] == [
        "aaaaaa"
    ]


def test_an_unfinished_dataset_is_not_complete(tmp_path: Path) -> None:
    directory = _dataset(tmp_path, "aaaaaa", reynolds=1, grid=[8, 8], steps=2)
    checkpoint = directory / "sim_checkpoints" / "step.pt"
    checkpoint.parent.mkdir()
    checkpoint.touch()

    [row] = _read(write_index(tmp_path) or Path())

    assert row["complete"] == "no"


def test_the_index_is_rebuilt_from_the_directories_not_appended_to(
    tmp_path: Path,
) -> None:
    _dataset(tmp_path, "aaaaaa", reynolds=1, grid=[8, 8], steps=2)
    write_index(tmp_path)
    _dataset(tmp_path, "bbbbbb", reynolds=2, grid=[8, 8], steps=2)

    rows = _read(write_index(tmp_path) or Path())

    assert [r["identity_key"] for r in rows] == ["aaaaaa", "bbbbbb"]
    assert [r["physics.parameters.reynolds"] for r in rows] == ["1", "2"]


def test_a_data_root_is_indexed_one_case_directory_at_a_time(
    tmp_path: Path, capsys: object
) -> None:
    one = tmp_path / "group" / "one"
    two = tmp_path / "group" / "two"
    _dataset(one, "aaaaaa", reynolds=1, grid=[8, 8], steps=2)
    _dataset(two, "bbbbbb", reynolds=2, grid=[8, 8], steps=2)

    assert case_directories(tmp_path) == [one, two]
    assert write_indices([one, one, tmp_path / "group" / "empty"]) == [
        one / INDEX_FILENAME
    ]

    main([str(tmp_path)])
    assert (one / INDEX_FILENAME).is_file()
    assert (two / INDEX_FILENAME).is_file()
    main([str(one)])
