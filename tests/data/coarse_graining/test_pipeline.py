# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The coarse-graining run: `neurde/data/coarse_graining/pipeline.py`.

``coarse_grain_data`` over a real rollout (a nine-frame run of the periodic
``testing/minimal`` box, written by the production driver) on the synchronous
scheduler, into ``tmp_path``.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from neurde.data.coarse_graining.config import (
    CoarseGrainConfig,
    default_coarse_grain_io_config,
)
from neurde.data.coarse_graining.ops.spectral import spectral_downsample_spatial
from neurde.data.coarse_graining.ops.vorticity import compute_vorticity_slab
from neurde.data.coarse_graining.pipeline import coarse_grain_data
from tests.support.rollout_files import written_rollout

GRID = 16
FRAMES = 9


@pytest.fixture(scope="module")
def rollout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The fine rollout: ``FRAMES`` frames on a ``GRID`` x ``GRID`` periodic box."""
    return written_rollout(
        "testing/minimal",
        f"case.discretization.spatial.grid=[{GRID},{GRID}]",
        tmp_path=tmp_path_factory.mktemp("fine"),
        steps=FRAMES,
    )


@pytest.fixture(scope="module")
def thinned_rollout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The fine rollout with every third step recorded: the other time slots stay at
    the fill value."""
    return written_rollout(
        "testing/minimal",
        f"case.discretization.spatial.grid=[{GRID},{GRID}]",
        tmp_path=tmp_path_factory.mktemp("thinned"),
        steps=FRAMES,
        io={"save_every_n": 3},
    )


def _config(rollout: Path, tmp_path: Path, **changes: Any) -> CoarseGrainConfig:
    """Halve the grid and the time axis, box filter, sync."""
    settings: dict[str, Any] = {
        "input_file": rollout,
        "output_dir": tmp_path / "out",
        "tier_layout": "flat",
        "targets_spatial": [GRID // 2, GRID // 2],
        "temporal_factor": 2,
        "scheduler": "sync",
        "filter": "box",
        "vorticity": "none",
        "io": {"backend": "hdf5", "compression": None, "async_writer": False},
    }
    return CoarseGrainConfig(**{**settings, **changes})


def test_box_coarsening_halves_the_grid_and_the_time_axis(
    rollout: Path, tmp_path: Path
) -> None:
    """Each coarse frame averages two fine frames and 2 x 2 cells; the four windows of
    the nine steps start at the first, and the ninth step is the dropped remainder."""
    config = _config(rollout, tmp_path, time_method="mean")

    coarse_grain_data(config)

    with h5py.File(rollout) as fine, h5py.File(config.output_file_path) as coarse:
        density = fine["observables/density"][()]
        blocks = density.reshape(1, 1, FRAMES, 8, 2, 8, 2)
        in_space = blocks.mean(axis=(4, 6))
        expected = in_space[:, :, :8].reshape(1, 1, 4, 2, 8, 8).mean(axis=3)
        assert coarse["observables/density"].shape == (1, 1, 4, 8, 8)
        assert coarse["observables/velocity"].shape == (1, 2, 4, 8, 8)
        np.testing.assert_allclose(
            coarse["observables/density"][()], expected, rtol=1e-12
        )
        np.testing.assert_array_equal(coarse["time/time_index"][()], np.arange(1, 5))


def test_the_initial_conditions_are_filtered_like_a_frame_and_not_reduced_in_time(
    rollout: Path, tmp_path: Path
) -> None:
    """
    ``initial_conditions/`` is a property of the format, not a slot of the time axis:

    it is one frame on the fine grid, and the coarse file carries it on the coarse grid,
    the 2 x 2 box mean of the fine one, whatever the temporal factor.
    """
    for factor in (1, 2, 4):
        config = _config(rollout, tmp_path / str(factor), temporal_factor=factor)

        coarse_grain_data(config)

        with h5py.File(rollout) as fine, h5py.File(config.output_file_path) as coarse:
            fine_ic = fine["initial_conditions/observables/density"][()]
            expected = fine_ic.reshape(1, 1, 1, 8, 2, 8, 2).mean(axis=(4, 6))
            np.testing.assert_allclose(
                coarse["initial_conditions/observables/density"][()],
                expected,
                rtol=1e-12,
            )
            assert coarse["initial_conditions/observables/density"].shape == (
                1,
                1,
                1,
                8,
                8,
            )


def test_the_initial_condition_vorticity_follows_the_coarse_velocity(
    rollout: Path, tmp_path: Path
) -> None:
    config = _config(rollout, tmp_path, vorticity="spectral")

    coarse_grain_data(config)

    with h5py.File(config.output_file_path) as coarse:
        velocity = coarse["initial_conditions/observables/velocity"][()]
        vorticity = coarse["initial_conditions/observables/vorticity"][()]
    expected = compute_vorticity_slab(velocity[0, :, 0], "spectral", spacing=[2.0, 2.0])
    np.testing.assert_allclose(vorticity[0, :, 0], expected, atol=1e-12)


def test_an_ignored_dataset_is_left_out_of_the_output(
    rollout: Path, tmp_path: Path
) -> None:
    config = _config(rollout, tmp_path, ignore_datasets=["F"])

    coarse_grain_data(config)

    with h5py.File(config.output_file_path) as coarse:
        assert "mesoscopic/dists/F" not in coarse
        assert "mesoscopic/dists/Feq" in coarse
        assert "observables/density" in coarse


def test_the_spectral_cutoff_filters_the_density_in_place_of_the_box_mean(
    rollout: Path, tmp_path: Path
) -> None:
    config = _config(
        rollout,
        tmp_path,
        filter="spectral_cutoff",
        temporal_factor=1,
    )

    coarse_grain_data(config)

    with h5py.File(rollout) as fine, h5py.File(config.output_file_path) as coarse:
        expected = spectral_downsample_spatial(
            fine["observables/density"][()], [3, 4], [8, 8]
        )
        np.testing.assert_allclose(
            coarse["observables/density"][()], expected, atol=1e-10
        )


def test_a_spectral_vorticity_is_recomputed_from_the_coarse_velocity(
    rollout: Path, tmp_path: Path
) -> None:
    config = _config(rollout, tmp_path, vorticity="spectral")

    coarse_grain_data(config)

    with h5py.File(config.output_file_path) as coarse:
        velocity = coarse["observables/velocity"][()]
        vorticity = coarse["observables/vorticity"][()]
    assert vorticity.shape == (1, 1, 4, 8, 8)
    expected = compute_vorticity_slab(velocity[0, :, 2], "spectral", spacing=[2.0, 2.0])
    np.testing.assert_allclose(vorticity[0, :, 2], expected, atol=1e-12)


def test_an_existing_output_is_left_alone_when_skipping(
    rollout: Path, tmp_path: Path
) -> None:
    config = _config(rollout, tmp_path, skip_existing=True)
    config.output_file_path.parent.mkdir(parents=True)
    config.output_file_path.write_bytes(b"keep")

    coarse_grain_data(config)

    assert config.output_file_path.read_bytes() == b"keep"


def test_a_target_that_does_not_divide_the_grid_is_refused(
    rollout: Path, tmp_path: Path
) -> None:
    config = _config(rollout, tmp_path, targets_spatial=[6, 6])

    with pytest.raises(ValueError, match="not divisible"):
        coarse_grain_data(config)


def test_a_temporal_factor_of_one_keeps_the_recorded_time_slots(
    thinned_rollout: Path, tmp_path: Path
) -> None:
    """With no time reduction the coarse file has the fine file's time axis: the slots
    the run did not record are unrecorded in it too (`time_index` is NaN there, as
    `time` is)."""
    config = _config(thinned_rollout, tmp_path, temporal_factor=1)

    coarse_grain_data(config)

    with (
        h5py.File(thinned_rollout) as fine,
        h5py.File(config.output_file_path) as coarse,
    ):
        assert np.isnan(fine["time/time_index"][()]).any()
        np.testing.assert_array_equal(
            coarse["time/time_index"][()], fine["time/time_index"][()]
        )
        np.testing.assert_array_equal(coarse["time/time"][()], fine["time/time"][()])


def test_a_mean_over_a_thinned_rollout_averages_the_frames_a_window_recorded(
    tmp_path: Path,
) -> None:
    """Every second step is recorded, so each window of two steps holds one recorded
    frame: the coarse frame is that frame, not a mean with the fill value."""
    thinned = written_rollout(
        "testing/minimal",
        f"case.discretization.spatial.grid=[{GRID},{GRID}]",
        tmp_path=tmp_path / "fine",
        steps=FRAMES,
        io={"save_every_n": 2},
    )
    config = _config(thinned, tmp_path, time_method="mean")

    coarse_grain_data(config)

    with h5py.File(thinned) as fine, h5py.File(config.output_file_path) as coarse:
        density = fine["observables/density"][()]
        assert np.isnan(density[0, 0, 2]).all()
        in_space = density.reshape(1, 1, FRAMES, 8, 2, 8, 2).mean(axis=(4, 6))
        expected = np.nanmean(in_space[:, :, :8].reshape(1, 1, 4, 2, 8, 8), axis=3)
        assert np.isfinite(expected).all()
        np.testing.assert_allclose(
            coarse["observables/density"][()], expected, rtol=1e-12
        )
        assert np.isfinite(coarse["time/time"][()]).all()
        np.testing.assert_array_equal(coarse["time/time_index"][()], np.arange(1, 5))


def test_a_time_window_with_no_recorded_frame_is_refused(
    thinned_rollout: Path, tmp_path: Path
) -> None:
    """Every third step is recorded: the last step of a window of two can be unrecorded
    (and a window of two, read by its mean, can hold none)."""
    config = _config(thinned_rollout, tmp_path, temporal_factor=2)

    with pytest.raises(ValueError, match="no recorded step"):
        coarse_grain_data(config)


def _spatial_mean(path: Path) -> np.ndarray:
    """The density of *path* averaged over 2 x 2 cells, frame by frame."""
    with h5py.File(path) as fine:
        density = fine["observables/density"][()]
    return density.reshape(1, 1, FRAMES, 8, 2, 8, 2).mean(axis=(4, 6))


@pytest.mark.parametrize(
    ("method", "slots"),
    [
        pytest.param("last", [3, 7], id="last"),
        pytest.param("center", [2, 6], id="center"),
    ],
)
def test_a_time_reduction_picks_one_frame_of_each_window_unless_it_averages(
    rollout: Path, tmp_path: Path, method: str, slots: list[int]
) -> None:
    """A coarse run's frame is the state at its step, so the default is the frame at the
    last step of each window of 4 (the middle one for ``center``)."""
    config = _config(rollout, tmp_path, temporal_factor=4, time_method=method)

    coarse_grain_data(config)

    with h5py.File(config.output_file_path) as coarse:
        np.testing.assert_allclose(
            coarse["observables/density"][()],
            _spatial_mean(rollout)[:, :, slots],
            rtol=1e-12,
        )
        with h5py.File(rollout) as fine:
            np.testing.assert_array_equal(
                coarse["time/time"][()], fine["time/time"][()][slots]
            )


def test_the_default_time_method_is_the_last_step_of_each_window(
    rollout: Path, tmp_path: Path
) -> None:
    settings: dict[str, Any] = {"input_file": rollout, "output_dir": tmp_path / "out"}
    assert CoarseGrainConfig(**settings).time_method == "last"
    config = _config(rollout, tmp_path)

    coarse_grain_data(config)

    with h5py.File(config.output_file_path) as coarse:
        np.testing.assert_allclose(
            coarse["observables/density"][()],
            _spatial_mean(rollout)[:, :, [1, 3, 5, 7]],
            rtol=1e-12,
        )


def test_a_time_reduction_of_a_thinned_rollout_reads_the_recorded_last_steps(
    tmp_path: Path,
) -> None:
    """
    Every second step is recorded and the windows are the pairs (1, 2), (3, 4), ...

    of steps: each ends on a recorded step, so each coarse frame is that step's state,
    and the unrecorded steps are never read.
    """
    thinned = written_rollout(
        "testing/minimal",
        f"case.discretization.spatial.grid=[{GRID},{GRID}]",
        tmp_path=tmp_path / "fine",
        steps=FRAMES,
        io={"save_every_n": 2},
    )
    config = _config(thinned, tmp_path)

    coarse_grain_data(config)

    with h5py.File(config.output_file_path) as coarse:
        np.testing.assert_allclose(
            coarse["observables/density"][()],
            _spatial_mean(thinned)[:, :, [1, 3, 5, 7]],
            rtol=1e-12,
        )
        assert coarse["time/time"][()].tolist() == [2.0, 4.0, 6.0, 8.0]


def test_a_scalar_initial_condition_field_is_copied_not_filtered(
    rollout: Path, tmp_path: Path
) -> None:
    """A field with a single cell (a uniform temperature, in the isothermal teacher) has
    nothing to coarsen: it is carried over, whatever the factors."""
    scalar = tmp_path / "scalar.h5"
    shutil.copy(rollout, scalar)
    with h5py.File(scalar, "a") as f:
        f.create_dataset(
            "initial_conditions/observables/reference_pressure",
            data=np.full((1,) * 5, 0.5),
        )
    config = _config(scalar, tmp_path, temporal_factor=4)

    coarse_grain_data(config)

    with h5py.File(config.output_file_path) as coarse:
        scalar_ic = coarse["initial_conditions/observables/reference_pressure"][()]
        assert scalar_ic.shape == (1,) * 5
        assert scalar_ic.item() == 0.5
        assert coarse["initial_conditions/observables/density"].shape == (1, 1, 1, 8, 8)


BLOSC2_FILTER_ID = 32026


def _blosc2_codec_settings(path: Path, dataset: str) -> tuple[int, ...]:
    """
    The level, the pre-filter and the codec of the Blosc2 filter of a dataset.

    They are the entries 4 to 6 of the ``cd_values`` of the filter, which also hold the
    chunk size and the block layout.
    """
    with h5py.File(path) as handle:
        plist = handle[dataset].id.get_create_plist()
        filters = {
            plist.get_filter(i)[0]: tuple(plist.get_filter(i)[2])
            for i in range(plist.get_nfilters())
        }
    return filters[BLOSC2_FILTER_ID][4:7]


def test_coarse_graining_compresses_with_the_codec_and_level_of_a_rollout(
    tmp_path: Path,
) -> None:
    """``io.compression=blosc2`` names one codec and one level: the coarse-grained file
    and a rollout written under the same ``io`` carry the same Blosc2 filter."""
    fine = written_rollout(
        "testing/minimal",
        f"case.discretization.spatial.grid=[{GRID},{GRID}]",
        tmp_path=tmp_path / "fine",
        steps=FRAMES,
        io={"compression": "blosc2"},
    )
    io = default_coarse_grain_io_config().model_copy(update={"async_writer": False})
    config = _config(fine, tmp_path, io=io)

    coarse_grain_data(config)

    assert _blosc2_codec_settings(config.output_file_path, "observables/density") == (
        _blosc2_codec_settings(fine, "observables/density")
    )
