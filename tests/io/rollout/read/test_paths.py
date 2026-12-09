# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/io/rollout/read/paths.py`: discovering the fields a grouped rollout holds."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from neurde.io.rollout.layout import (
    MESOSCOPIC_DISK_GROUP,
    discretization_for_rollout_export,
)
from neurde.io.rollout.read.file import InMemoryRolloutFile
from neurde.io.rollout.read.paths import (
    discover_field_inventory,
    discover_field_inventory_from_paths,
    grouped_dataset_path,
    infer_layout_profile,
    list_group_child_keys_from_paths,
    list_group_dataset_keys,
    list_mesoscopic_scalar_keys,
    list_observable_keys,
    list_observable_keys_from_paths,
)
from neurde.io.rollout.write import write_paired_forecast_file
from tests.support.rollout_files import written_rollout


def _flat_layout() -> dict[str, np.ndarray]:
    """The paths of a grouped rollout, with arrays of the shapes the writer gives."""
    density = np.zeros((1, 1, 4, 2, 2), dtype=np.float64)
    return {
        "observables/density": density,
        "observables/velocity": density + 1.0,
        "mesoscopic/dists/F": density + 2.0,
        "mesoscopic/stability_scale": density[..., :1, :, :],
        "time/time": np.arange(4, dtype=np.float64),
        "time/time_index": np.arange(4, dtype=np.int64),
    }


def test_the_keys_of_a_real_rollout_are_the_groups_children(tmp_path: Path) -> None:
    path = written_rollout(
        "testing/minimal_compressible",
        "case.discretization.spatial.grid=[4,4]",
        tmp_path=tmp_path,
        steps=2,
    )

    with h5py.File(path, "r") as handle:
        scalars = sorted(
            name
            for name, node in handle["mesoscopic"].items()
            if isinstance(node, h5py.Dataset)
        )
        assert list_observable_keys(handle) == sorted(handle["observables"])
        assert list_mesoscopic_scalar_keys(handle) == scalars
        assert list_group_dataset_keys(handle, MESOSCOPIC_DISK_GROUP) == scalars
        assert "stability_scale" in scalars
        assert infer_layout_profile(handle) == "single"


def test_a_paired_forecast_file_lists_its_observables_and_is_inferred_paired(
    tmp_path: Path,
) -> None:
    path = tmp_path / "forecast.h5"
    field = np.zeros((1, 1, 3, 2, 2), dtype=np.float64)
    write_paired_forecast_file(
        path,
        backend="hdf5",
        discretization=discretization_for_rollout_export((2, 2), 3),
        arrays={
            "observables/density/pred": field,
            "observables/density/target": field + 1,
            "observables/velocity/pred": field + 2,
            "observables/velocity/target": field + 3,
            "time/time_index": np.array([1, 2, 3], dtype=np.int64),
        },
    )

    with h5py.File(path, "r") as handle:
        assert list_observable_keys(handle) == ["density", "velocity"]
        assert infer_layout_profile(handle) == "paired"


def test_discover_field_inventory_from_in_memory_file() -> None:
    handle = InMemoryRolloutFile(
        datasets=_flat_layout(), attrs={"discretization": "{}"}
    )

    inventory = discover_field_inventory(handle)

    assert inventory.observables == ("density", "velocity")
    assert inventory.mesoscopic == ("stability_scale",)
    assert inventory.dists == ("F",)
    assert inventory.has("F", source="dists")
    assert list_observable_keys(handle) == ["density", "velocity"]
    assert list_mesoscopic_scalar_keys(handle) == ["stability_scale"]


def test_discover_field_inventory_from_paths() -> None:
    paths = list(_flat_layout())

    inventory = discover_field_inventory_from_paths(paths)

    assert list_observable_keys_from_paths(paths) == ["density", "velocity"]
    assert list_group_child_keys_from_paths(paths, MESOSCOPIC_DISK_GROUP) == [
        "stability_scale"
    ]
    assert inventory.observables == ("density", "velocity")
    assert inventory.mesoscopic == ("stability_scale",)
    assert inventory.dists == ("F",)


def test_grouped_dataset_path_resolves_and_raises() -> None:
    handle = InMemoryRolloutFile(
        datasets=_flat_layout(), attrs={"discretization": "{}"}
    )

    assert (
        grouped_dataset_path(handle, "observables", "density") == "observables/density"
    )
    assert (
        grouped_dataset_path(handle, "mesoscopic", "stability_scale")
        == "mesoscopic/stability_scale"
    )
    assert grouped_dataset_path(handle, "dists", "F") == "mesoscopic/dists/F"
    assert grouped_dataset_path(handle, "observables", "time") == "time/time"
    with pytest.raises(KeyError, match="observables/stability_scale"):
        grouped_dataset_path(handle, "observables", "stability_scale")


def test_list_observable_keys_paired_from_paths() -> None:
    paths = [
        "observables/velocity/pred",
        "observables/velocity/target",
        "observables/density/pred",
        "time/time_index",
    ]

    assert list_observable_keys_from_paths(paths) == ["density", "velocity"]
