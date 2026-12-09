# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/io/rollout/read/grouped.py`: reading a grouped rollout one saved time at a time.

The files are what the production driver wrote: a 1-D finite-volume rollout for the macroscopic
slabs, and a compressible LBM rollout for the mesoscopic scalars and the populations.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from neurde.io.rollout.read.grouped import GroupedRolloutReader, StoredArray
from neurde.io.rollout.read.reference import ReferenceAttrs
from tests.support.contexts import grid_config
from tests.support.rollout_files import (
    DT_PHYSICAL,
    rollout_copy,
    write_grouped_rollout_file,
    write_rollout,
    written_rollout,
)

NX, STEPS = 8, 4


@pytest.fixture(scope="module")
def sod_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return written_rollout(
        "sod/default",
        f"case.discretization.spatial.grid=[{NX}]",
        tmp_path=tmp_path_factory.mktemp("sod"),
        steps=STEPS,
    )


@pytest.fixture(scope="module")
def lbm_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return written_rollout(
        "testing/minimal_compressible",
        "case.discretization.spatial.grid=[4,4]",
        tmp_path=tmp_path_factory.mktemp("lbm"),
        steps=STEPS,
    )


def test_the_reader_describes_a_one_dimensional_rollout(sod_path: Path) -> None:
    with GroupedRolloutReader.open(sod_path) as reader:
        meta = reader.meta()

    assert meta.dimension == 1
    assert meta.n_times == STEPS
    assert {"density", "velocity", "temperature", "pressure"} <= set(
        meta.contents.observables
    )
    assert meta.discretization.spatial.grid == [NX]
    assert meta.reference == ReferenceAttrs(
        group="sod", case_id=meta.reference.case_id, gamma=meta.reference.gamma
    )
    assert meta.reference.group == "sod"


def test_a_file_that_names_its_group_only_as_case_has_no_reference_group(
    sod_path: Path, tmp_path: Path
) -> None:
    """The reader takes the group from ``group`` alone, so ``case`` gives none."""
    path = rollout_copy(sod_path, tmp_path / "old_case.h5")
    with h5py.File(path, "a") as handle:
        handle.attrs["case"] = handle.attrs["group"]
        del handle.attrs["group"]

    with GroupedRolloutReader.open(path) as reader:
        reference = reader.meta().reference

    assert reference.group == ""
    assert reference.missing() == ("group",)


@pytest.mark.parametrize("field", ["density", "temperature", "pressure"])
def test_a_slab_is_the_file_dataset_at_that_saved_step(
    sod_path: Path, field: str
) -> None:
    with GroupedRolloutReader.open(sod_path) as reader:
        slab = reader.read_slab(field, 2)
        series = reader.read_field_series(field)
    with h5py.File(sod_path, "r") as f:
        stored = f[f"observables/{field}"][0, 0]

    assert slab.shape == (NX,)
    np.testing.assert_array_equal(slab, stored[2])
    assert series.shape == (STEPS, NX)
    np.testing.assert_array_equal(series, stored)


def test_a_negative_time_index_counts_from_the_last_saved_step(sod_path: Path) -> None:
    with GroupedRolloutReader.open(sod_path) as reader:
        last = reader.read_slab("density", -1)
        explicit = reader.read_slab("density", STEPS - 1)

    np.testing.assert_array_equal(last, explicit)


def test_a_vector_observable_is_read_one_channel_at_a_time(lbm_path: Path) -> None:
    with GroupedRolloutReader.open(lbm_path) as reader:
        ux = reader.read_slab("velocity", 0, channel=0)
        uy = reader.read_slab("velocity", 0, channel=1)

    assert ux.shape == uy.shape == (4, 4)


def test_mesoscopic_scalars_and_populations_are_read_from_their_own_sources(
    lbm_path: Path,
) -> None:
    with GroupedRolloutReader.open(lbm_path) as reader:
        meta = reader.meta()
        scale = reader.read_slab("stability_scale", 2, source="mesoscopic")
        f0 = reader.read_slab("F", 1, source="dists", channel=0)
        f1 = reader.read_slab("F", 1, source="dists", channel=1)

    assert meta.has("stability_scale", source="mesoscopic")
    assert {"F", "G"} <= set(meta.contents.dists)
    assert scale.shape == f0.shape == (4, 4)
    assert np.isfinite(scale).all()
    assert not np.allclose(f0, f1)


def test_the_reader_returns_both_time_channels(tmp_path: Path) -> None:
    path = write_rollout(tmp_path, with_convection=True)

    with GroupedRolloutReader.open(path) as reader:
        physical = reader.read_time_values(channel="physical")
        convective = reader.read_time_values(channel="convection")

    assert physical[1] == pytest.approx(DT_PHYSICAL)
    assert convective[1] == pytest.approx(0.1)


def test_a_missing_time_channel_raises_instead_of_reinterpreting(
    tmp_path: Path,
) -> None:
    path = write_rollout(tmp_path, with_convection=False)

    with GroupedRolloutReader.open(path) as reader:
        assert reader.read_time_values(channel="physical")[1] == pytest.approx(
            DT_PHYSICAL
        )
        with pytest.raises(KeyError, match="time/time_convection"):
            reader.read_time_values(channel="convection")


def test_a_missing_convective_channel_of_an_adios2_file_raises_too(
    tmp_path: Path,
) -> None:
    """The step index is the fallback of the physical clock only: a plot told that the
    index is convective time would label crossings that never happened."""
    path = write_grouped_rollout_file(
        tmp_path / "rollout.bp",
        backend="adios2",
        discretization=grid_config((4, 4)),
        observables={"density": np.ones((1, 1, 4, 4, 4), dtype=np.float64)},
        dists={},
        time=np.arange(4, dtype=np.float64) * DT_PHYSICAL,
        time_index=np.arange(4, dtype=np.int64),
    )

    with GroupedRolloutReader.open(path) as reader:
        with pytest.raises(KeyError, match="time_convection"):
            reader.read_time_values(channel="convection")


def test_a_vector_slab_keeps_its_channel_axis(lbm_path: Path) -> None:
    with GroupedRolloutReader.open(lbm_path) as reader:
        slab = reader.read_vector_slab("velocity", 1)
    with h5py.File(lbm_path, "r") as handle:
        stored = handle["observables/velocity"][0, :, 1]

    assert slab.shape == (2, 4, 4)
    np.testing.assert_array_equal(slab, stored)


def test_the_reader_lists_every_array_of_the_file_with_its_shape_and_type(
    lbm_path: Path,
) -> None:
    with GroupedRolloutReader.open(lbm_path) as reader:
        listed = reader.datasets()
    stored: dict[str, StoredArray] = {}
    with h5py.File(lbm_path, "r") as handle:
        handle.visititems(
            lambda name, node: (
                stored.__setitem__(name, StoredArray(node.shape, node.dtype))
                if isinstance(node, h5py.Dataset)
                else None
            )
        )

    assert listed == stored
    assert "observables/density" in listed
    assert "initial_conditions/mesoscopic/dists/F" in listed
    density = listed["observables/density"]
    assert density.nbytes == int(np.prod(density.shape)) * 8


def test_the_initial_condition_is_the_stored_state_before_the_first_step(
    lbm_path: Path,
) -> None:
    with GroupedRolloutReader.open(lbm_path) as reader:
        density = reader.read_initial_condition("density")
        populations = reader.read_initial_condition("F", source="dists")
        start = reader.read_time_values()[0]
    with h5py.File(lbm_path, "r") as handle:
        stored_density = handle["initial_conditions/observables/density"][...]
        stored_populations = handle["initial_conditions/mesoscopic/dists/F"][...]

    assert density.shape == (1, 1, 1, 4, 4)
    np.testing.assert_array_equal(density, stored_density)
    np.testing.assert_array_equal(populations, stored_populations)
    assert start > 0.0


def test_an_initial_condition_that_the_file_lacks_or_a_bad_source_is_refused(
    lbm_path: Path,
) -> None:
    with GroupedRolloutReader.open(lbm_path) as reader:
        with pytest.raises(KeyError, match="initial_conditions/observables/entropy"):
            reader.read_initial_condition("entropy")
        with pytest.raises(ValueError, match="source dict"):
            reader.read_initial_condition("density", source="nowhere")


def test_an_adios2_file_has_neither_a_listing_nor_an_initial_condition(
    tmp_path: Path,
) -> None:
    path = write_grouped_rollout_file(
        tmp_path / "rollout.bp",
        backend="adios2",
        discretization=grid_config((4, 4)),
        observables={"density": np.ones((1, 1, 4, 4, 4), dtype=np.float64)},
        dists={},
        time=np.arange(4, dtype=np.float64) * DT_PHYSICAL,
        time_index=np.arange(4, dtype=np.int64),
    )

    with GroupedRolloutReader.open(path) as reader:
        with pytest.raises(NotImplementedError, match="HDF5 rollout"):
            reader.datasets()
        with pytest.raises(NotImplementedError, match="stores no initial condition"):
            reader.read_initial_condition("density")


def test_a_file_without_a_physics_dimension_is_refused(tmp_path: Path) -> None:
    path = write_rollout(tmp_path, with_convection=False)
    with h5py.File(path, "a") as f:
        del f.attrs["physical_dimension"]

    with pytest.raises(ValueError, match="physical_dimension"):
        GroupedRolloutReader.open(path).meta()
