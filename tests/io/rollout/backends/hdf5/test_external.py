# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`tests/support/external_rollout.py`: a rollout another solver produced.

A file the external writer lays down is read back by h5py (its datasets, chunks, fill,
attributes), by the rollout scan that finds the recorded slots, and by `NeurdeDataset`,
which is what a model trains from. A real thinned rollout of the production recorder
(``testing/minimal`` with every third step saved) is the reference for the layout of
what both write.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.components.io import IOConfig
from neurde.io.rollout.attrs import (
    LAST_COMPLETED_STEP_ATTR,
    PHYSICAL_DIMENSION_ATTR,
    ROLLOUT_STATUS_ATTR,
    SEGMENT_PRED_LENGTH_ATTR,
    TOTAL_PRED_LENGTH_ATTR,
)
from neurde.io.rollout.backends.hdf5.dataset_creation import (
    h5_chunks_for_time_slab_writes,
)
from neurde.io.rollout.backends.hdf5.geometry import read_recording_geometry
from neurde.io.rollout.geometry_metadata import recording_geometry_from_masks
from neurde.io.rollout.read.file import open_rollout_file
from neurde.io.rollout.scan import recorded_time_slots
from tests.support.datasets import rollout_dataset
from tests.support.external_rollout import ExternalFrame, ExternalRolloutWriter
from tests.support.rollout_files import written_rollout

NX, NY = 8, 6
STEPS = 20
SAVED = (5, 10, 15, 20)
DT = 0.1
SOLID = np.zeros((NX, NY), dtype=bool)
SOLID[2:4, 1:3] = True


def discretization() -> DiscretizationConfig:
    return DiscretizationConfig.model_validate(
        {
            "spatial": {"type": "provided", "grid": [NX, NY], "resolution": 0.5},
            "temporal": {"type": "provided", "grid": STEPS, "resolution": DT},
        }
    )


def frame(step: int) -> ExternalFrame:
    """Velocity ``(2, X, Y)`` and pressure ``(1, X, Y)`` that name their step."""
    return ExternalFrame(
        time=step * DT,
        observables={
            "velocity": np.full((2, NX, NY), step, dtype=np.float64)
            + np.arange(2)[:, None, None],
            "pressure": np.full((1, NX, NY), 100.0 + step),
        },
        obstacles={"fluid_mask": (~SOLID).astype(np.float64)},
    )


def write(
    path: Path, *, io: IOConfig | None = None, steps: tuple[int, ...] = (0, *SAVED)
) -> Path:
    with ExternalRolloutWriter(
        path,
        discretization=discretization(),
        io=io,
        attrs={"source": "unit test"},
        unit_labels={"velocity": "cm/s", "pressure": "cm^2/s^2"},
        geometry=recording_geometry_from_masks(solid=SOLID),
    ) as writer:
        for step in steps:
            writer.write_frame(step, frame(step))
    return path


@pytest.fixture(scope="module")
def external(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write(tmp_path_factory.mktemp("external") / "rollout.h5")


def test_a_frame_lands_in_the_slot_of_the_step_it_follows(external: Path) -> None:
    with h5py.File(external) as f:
        pressure = f["observables/pressure"]
        assert pressure.shape == (1, 1, STEPS, NX, NY)
        for step in SAVED:
            np.testing.assert_array_equal(pressure[0, 0, step - 1], 100.0 + step)
        index = f["time/time_index"][...]
        assert np.flatnonzero(np.isfinite(index)).tolist() == [s - 1 for s in SAVED]
        np.testing.assert_array_equal(index[np.isfinite(index)], SAVED)
        np.testing.assert_allclose(
            f["time/time"][...][np.isfinite(index)], np.array(SAVED) * DT
        )


def test_the_step_zero_state_is_the_initial_condition_not_a_slot(
    external: Path,
) -> None:
    with h5py.File(external) as f:
        velocity = f["initial_conditions/observables/velocity"]
        assert velocity.shape == (1, 2, 1, NX, NY)
        np.testing.assert_array_equal(
            velocity[0, :, 0], frame(0).observables["velocity"]
        )
        assert f["initial_conditions/obstacles/fluid_mask"].shape == (NX, NY, 1)
        assert f["initial_conditions/time/time_index"][...].tolist() == [0.0]
        assert f["initial_conditions/time/time"].shape == (1,)


def test_the_slots_between_saved_steps_cost_no_storage(external: Path) -> None:
    with h5py.File(external) as f:
        frame_bytes = 1 * NX * NY * 8
        assert (
            f["observables/pressure"].id.get_storage_size() == len(SAVED) * frame_bytes
        )
        assert f["observables/velocity"].id.get_storage_size() == (
            len(SAVED) * 2 * frame_bytes
        )
        assert f["observables/pressure"].chunks == (1, 1, 1, NX, NY)
        assert np.isnan(f["observables/pressure"].fillvalue)


def test_the_recorded_slots_are_those_a_reader_finds(external: Path) -> None:
    with open_rollout_file(external) as handle:
        assert recorded_time_slots(handle).tolist() == [s - 1 for s in SAVED]


def test_an_obstacle_mask_has_time_after_its_first_two_axes(external: Path) -> None:
    with h5py.File(external) as f:
        mask = f["obstacles/fluid_mask"]
        assert mask.shape == (NX, NY, STEPS)
        assert mask.chunks == (NX, NY, 1)
        np.testing.assert_array_equal(mask[:, :, SAVED[0] - 1], ~SOLID)


def test_the_completion_attributes_say_the_run_finished(external: Path) -> None:
    with h5py.File(external) as f:
        assert f.attrs[ROLLOUT_STATUS_ATTR] == "complete"
        assert f.attrs[LAST_COMPLETED_STEP_ATTR] == STEPS
        assert f.attrs[TOTAL_PRED_LENGTH_ATTR] == STEPS
        assert f.attrs[SEGMENT_PRED_LENGTH_ATTR] == STEPS
        assert "neurde_completed_sim_steps_global" not in f.attrs
        assert f.attrs[PHYSICAL_DIMENSION_ATTR] == 2
        assert f.attrs["source"] == "unit test"
        assert f["observables/velocity"].attrs["units"] == "cm/s"


def test_the_geometry_is_written_once_and_read_back(external: Path) -> None:
    with h5py.File(external) as f:
        geometry = read_recording_geometry(f)
    np.testing.assert_array_equal(geometry.solid.astype(bool), SOLID)
    np.testing.assert_array_equal(geometry.fluid.astype(bool), ~SOLID)


def test_a_block_that_raises_leaves_the_file_marked_failed(tmp_path: Path) -> None:
    path = tmp_path / "rollout.h5"
    with pytest.raises(RuntimeError, match="boom"):
        with ExternalRolloutWriter(path, discretization=discretization()) as writer:
            writer.write_frame(5, frame(5))
            writer.write_frame(10, frame(10))
            raise RuntimeError("boom")
    with h5py.File(path) as f:
        assert f.attrs[ROLLOUT_STATUS_ATTR] == "failed"
        assert f.attrs[LAST_COMPLETED_STEP_ATTR] == 10


@pytest.mark.parametrize("step", [-1, STEPS + 1])
def test_a_step_outside_the_run_is_refused(tmp_path: Path, step: int) -> None:
    with ExternalRolloutWriter(
        tmp_path / "rollout.h5", discretization=discretization()
    ) as writer:
        with pytest.raises(ValueError, match="outside the run"):
            writer.write_frame(step, frame(5))


def test_an_obstacle_that_is_not_a_spatial_mask_is_refused(tmp_path: Path) -> None:
    pose = ExternalFrame(
        time=0.5, observables=frame(5).observables, obstacles={"center": np.zeros(2)}
    )
    with ExternalRolloutWriter(
        tmp_path / "rollout.h5", discretization=discretization()
    ) as writer:
        with pytest.raises(ValueError, match="only a spatial mask"):
            writer.write_frame(5, pose)


def test_compression_changes_the_storage_and_not_the_values(
    tmp_path: Path, external: Path
) -> None:
    compressed = write(
        tmp_path / "compressed.h5",
        io=IOConfig(compression="blosc2", blosc2_cname="zstd", compression_level=1),
    )
    with h5py.File(compressed) as c, h5py.File(external) as p:
        for name in (
            "observables/velocity",
            "observables/pressure",
            "obstacles/fluid_mask",
        ):
            np.testing.assert_array_equal(c[name][...], p[name][...])
        assert c["observables/pressure"].id.get_create_plist().get_nfilters() == 1
        assert c["observables/pressure"].id.get_storage_size() < (
            p["observables/pressure"].id.get_storage_size()
        )
        assert c["time/time_index"].id.get_create_plist().get_nfilters() == 0


def test_the_dataset_trains_from_a_file_with_no_density(external: Path) -> None:
    dataset = rollout_dataset(
        external,
        model_type="surrogate",
        input_dists=None,
        target_dists=None,
        input_observables=("velocity", "pressure"),
        target_observables=("velocity", "pressure"),
        input_obstacles=("fluid_mask",),
    )

    assert dataset.recorded_slots.tolist() == [s - 1 for s in SAVED]
    assert dataset.recorded_steps.tolist() == list(SAVED)
    assert len(dataset) == len(SAVED) - 1
    sample = dataset[0]
    np.testing.assert_array_equal(
        sample.input.observables["pressure"].numpy(), np.full((1, NX, NY), 105.0)
    )
    np.testing.assert_array_equal(
        sample.target.observables["pressure"].numpy().reshape(-1, NX, NY)[0],
        np.full((NX, NY), 110.0),
    )
    np.testing.assert_array_equal(
        sample.input.obstacles["fluid_mask"].numpy().reshape(NX, NY), ~SOLID
    )


def test_the_layout_is_the_one_the_production_recorder_writes(
    tmp_path: Path, external: Path
) -> None:
    reference = written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[4,4]",
        tmp_path=tmp_path,
        steps=9,
        io={"save_every_n": 3, "use_fill_value": True},
    )
    with h5py.File(reference) as ref, h5py.File(external) as ours:

        def layout(f: h5py.File, name: str) -> tuple[object, ...]:
            node = f[name]
            return (
                len(node.shape),
                node.dtype,
                node.chunks[:3]
                if len(node.shape) > 3
                else node.chunks == h5_chunks_for_time_slab_writes(node.shape),
                np.isnan(node.fillvalue),
            )

        for name in ("observables/velocity", "time/time", "time/time_index"):
            assert layout(ours, name) == layout(ref, name), name
        ref_slots = np.flatnonzero(np.isfinite(ref["time/time_index"][...]))
        assert ref_slots.tolist()[0] == 0  # step 1: the recorder's first slot is step 1
        assert ref["time/time_index"][ref_slots[1]] == 3
        assert ours["time/time_index"][SAVED[0] - 1] == SAVED[0]
        ic = "initial_conditions/observables/velocity"
        assert ref[ic].shape[:3] == ours[ic].shape[:3] == (1, 2, 1)
        assert ref[ic].chunks == ours[ic].chunks is None
        for attr in (
            ROLLOUT_STATUS_ATTR,
            LAST_COMPLETED_STEP_ATTR,
            SEGMENT_PRED_LENGTH_ATTR,
            TOTAL_PRED_LENGTH_ATTR,
        ):
            assert attr in ref.attrs and attr in ours.attrs
