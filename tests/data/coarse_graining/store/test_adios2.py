# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The coarse-graining ADIOS2 store: `neurde/data/coarse_graining/store/adios2.py`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from neurde.data.coarse_graining.config import CoarseGrainConfig
from neurde.data.coarse_graining.pipeline import coarse_grain_data
from neurde.io.rollout.read.file import ArrayDataset, open_rollout_file
from neurde.io.rollout.read.paths import RolloutHandle
from tests.support.rollout_files import written_rollout


def test_a_rollout_coarsens_into_a_bp_stream_of_the_hdf5_means(
    tmp_path: Path,
) -> None:
    """Both stores coarsen the same real HDF5 rollout, so only the output store
    differs: the ADIOS2 stream holds the block means the HDF5 file holds."""
    rollout = written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[16,16]",
        tmp_path=tmp_path / "rollout",
        steps=9,
    )
    results = {}
    time_index = np.zeros(0, dtype=np.int64)
    for backend, suffix in (("hdf5", ".h5"), ("adios2", ".bp")):
        config = CoarseGrainConfig(
            input_file=rollout,
            output_dir=tmp_path / f"out-{backend}",
            tier_layout="flat",
            targets_spatial=[8, 8],
            temporal_factor=2,
            scheduler="sync",
            vorticity="none",
            io={"backend": backend, "compression": None, "async_writer": False},
        )
        coarse_grain_data(config)
        assert config.output_file_path.suffix == suffix
        with open_rollout_file(config.output_file_path, backend="auto") as handle:
            results[backend] = np.asarray(handle["observables/density"][()])
            if backend == "adios2":
                time_index = np.asarray(handle["time/time_index"][()])

    np.testing.assert_allclose(results["adios2"], results["hdf5"], rtol=1e-12)
    assert np.issubdtype(time_index.dtype, np.integer)


def test_a_bp_rollout_coarsens_into_a_bp_stream(tmp_path: Path) -> None:
    rollout = written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[16,16]",
        tmp_path=tmp_path / "rollout",
        steps=9,
        backend="adios2",
    )
    config = CoarseGrainConfig(
        input_file=rollout,
        output_dir=tmp_path / "out",
        tier_layout="flat",
        targets_spatial=[8, 8],
        temporal_factor=2,
        scheduler="sync",
        vorticity="none",
        io={"backend": "adios2", "compression": None, "async_writer": False},
    )

    coarse_grain_data(config)

    with open_rollout_file(config.output_file_path, backend="auto") as handle:
        assert handle["observables/density"].shape[-2:] == (8, 8)
        assert np.issubdtype(
            np.asarray(handle["time/time_index"][()]).dtype, np.integer
        )


def test_a_bp_stream_carries_the_initial_condition_group_an_hdf5_file_does(
    tmp_path: Path,
) -> None:
    """One standard for the initial condition: the stream's first step holds it (no
    frame), and read back it has the group, the names, the shapes and the values of the
    HDF5 file, the vorticity recomputed from the filtered velocity included."""
    rollout = written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[16,16]",
        tmp_path=tmp_path / "rollout",
        steps=8,
    )
    handles = {}
    for backend in ("hdf5", "adios2"):
        config = CoarseGrainConfig(
            input_file=rollout,
            output_dir=tmp_path / f"out-{backend}",
            tier_layout="flat",
            targets_spatial=[8, 8],
            temporal_factor=2,
            scheduler="sync",
            vorticity="spectral",
            io={"backend": backend, "compression": None, "async_writer": False},
        )
        coarse_grain_data(config)
        handle = open_rollout_file(config.output_file_path, backend="auto")
        handles[backend] = {
            name: np.asarray(dataset[...])
            for name, dataset in _datasets(handle).items()
            if name.startswith("initial_conditions/") or name == "time/time_index"
        }
        handle.close()

    hdf5, adios2 = handles["hdf5"], handles["adios2"]
    assert set(adios2) == set(hdf5)
    assert "initial_conditions/observables/vorticity" in adios2
    for name, values in hdf5.items():
        assert adios2[name].shape == values.shape, name
        np.testing.assert_allclose(
            adios2[name], values, rtol=1e-10, atol=1e-12, err_msg=name
        )


def _datasets(handle: RolloutHandle) -> dict[str, ArrayDataset]:
    found: dict[str, ArrayDataset] = {}

    def keep(name: str, item: ArrayDataset) -> None:
        if hasattr(item, "shape"):  # a group has none
            found[name] = item

    handle.visititems(keep)
    return found


def test_the_geometry_masks_of_a_bp_stream_are_on_the_coarse_grid(
    tmp_path: Path,
) -> None:
    """The masks describe the cells of the fields, so they follow the fields."""
    rollout = written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[16,16]",
        tmp_path=tmp_path / "rollout",
        steps=9,
    )
    config = CoarseGrainConfig(
        input_file=rollout,
        output_dir=tmp_path / "out",
        tier_layout="flat",
        targets_spatial=[8, 8],
        temporal_factor=2,
        scheduler="sync",
        vorticity="none",
        io={"backend": "adios2", "compression": None, "async_writer": False},
    )

    coarse_grain_data(config)

    with open_rollout_file(config.output_file_path, backend="auto") as handle:
        for name in ("solid", "fluid", "blanked"):
            assert handle[f"geometry/masks/{name}"].shape == (8, 8)
