# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The rollout dataset: `neurde/data/rollout/dataset.py`.

`NeurdeDataset` over rollout files the production driver wrote (a 4 x 4 periodic box of
``testing/minimal``): what it reads from the grouped layout, which samples it counts and
how it lays targets ahead of an input frame.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Literal

import h5py
import numpy as np
import pytest
import torch
from hypothesis import given
from neurde.config.components.augmentation import GeometricAugmentationConfig
from neurde.data.augmentation import GeometricAugmentation
from neurde.io.rollout.attrs import (
    CHARACTERISTIC_SCALES_ATTR,
)
from neurde.io.rollout.read.file import open_rollout_file
from neurde.io.rollout.read.grouped import GroupedRolloutReader
from neurde.training.deps import ModelType
from tests.support import strategies as st_k
from tests.support.assertions import present
from tests.support.cases import compose_case
from tests.support.datasets import rollout_dataset, tiny_dataset
from tests.support.rollout_files import written_rollout

FRAMES = 40
GRID = "case.discretization.spatial.grid=[4,4]"
RECONSTRUCT_FEQ = {"Feq": {"type": "extended"}}


@pytest.fixture(scope="module")
def rollout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The file every read test reads: ``FRAMES`` frames of ``F``, ``Feq`` and observables."""
    return written_rollout(
        "testing/minimal",
        GRID,
        tmp_path=tmp_path_factory.mktemp("neurde_dataset"),
        steps=FRAMES,
    )


@pytest.fixture(scope="module")
def rollout_without_equilibria(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The same run with ``io.record_equilibria=false``: no ``Feq`` on disk."""
    return written_rollout(
        "testing/minimal",
        GRID,
        tmp_path=tmp_path_factory.mktemp("neurde_dataset_no_feq"),
        steps=FRAMES,
        io={"record_equilibria": False},
    )


@pytest.fixture(scope="module")
def thinned_rollout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The same run with every third step recorded: the other slots stay at the fill
    value."""
    return written_rollout(
        "testing/minimal",
        GRID,
        tmp_path=tmp_path_factory.mktemp("neurde_dataset_thinned"),
        steps=FRAMES,
        io={"save_every_n": 3},
    )


@pytest.fixture(scope="module")
def burst_rollout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    Steps 4-5, 9-10, ...

    recorded (``io.save_every_n=5``, ``io.save_burst=2``).
    """
    return written_rollout(
        "testing/minimal",
        GRID,
        tmp_path=tmp_path_factory.mktemp("neurde_dataset_burst"),
        steps=FRAMES,
        io={"save_every_n": 5, "save_burst": 2},
    )


def _frames(path: Path, name: str) -> np.ndarray:
    with h5py.File(path) as handle:
        return handle[name][()]


# ---- what is read ---------------------------------------------------------------------


def test_non_temporal_learned_closure_may_share_all_observables_on_input_and_target(
    rollout: Path,
) -> None:
    """The learned closure presets say ``observables: all`` on both sides; the equilibrium lives
    in ``target_dists``, so the overlap is allowed."""
    dataset = rollout_dataset(
        rollout,
        is_temporal=False,
        input_dists=["F"],
        input_observables="all",
        target_dists=["Feq"],
        target_observables="all",
    )

    sample = dataset[0]

    assert "F" in sample.input.dists
    assert "Feq" in sample.target.dists
    assert set(sample.input.observables) >= {
        "density",
        "velocity",
        "time",
        "time_index",
    }


def test_the_distributions_are_read_from_the_mesoscopic_group(rollout: Path) -> None:
    dataset = rollout_dataset(
        rollout,
        is_temporal=False,
        input_dists=["F"],
        input_observables=None,
        target_dists=["Feq"],
        target_observables=None,
    )

    sample = dataset[0]

    assert sample.input.dists["F"].shape == (9, 4, 4)
    assert sample.target.dists["Feq"].shape == (9, 4, 4)
    np.testing.assert_array_equal(
        sample.input.dists["F"].numpy(), _frames(rollout, "mesoscopic/dists/F")[0, :, 0]
    )


@pytest.mark.parametrize(
    "observables", ["all", ["density", "velocity"]], ids=["all", "named"]
)
def test_the_observables_are_read_from_the_observables_group(
    rollout: Path, observables: str | list[str]
) -> None:
    """``all`` expands to every key under ``observables/``; a list reads just those."""
    dataset = rollout_dataset(
        rollout,
        is_temporal=False,
        input_dists=["F"],
        input_observables=observables,
        target_dists=["Feq"],
        target_observables=["pressure"],
    )

    inputs = dataset[0].input.observables

    assert set(inputs) >= {"density", "velocity", "time", "time_index"}
    assert inputs["density"].shape == (1, 4, 4)
    assert inputs["velocity"].shape == (2, 4, 4)
    np.testing.assert_array_equal(
        inputs["density"].numpy(), _frames(rollout, "observables/density")[0, :, 0]
    )


def test_the_clocks_are_read_from_the_time_group(rollout: Path) -> None:
    dataset = rollout_dataset(
        rollout,
        input_dists=None,
        input_observables=["density"],
        target_dists=None,
        target_observables=["pressure"],
    )

    inputs = dataset[0].input.observables

    assert float(inputs["time"][0]) == _frames(rollout, "time/time")[0]
    assert int(inputs["time_index"][0]) == _frames(rollout, "time/time_index")[0]


def test_a_real_adios2_rollout_is_read_like_an_hdf5_one(tmp_path: Path) -> None:
    """The ``.bp`` stream the ADIOS2 writer leaves is read through the same dataset; its
    discretization, units and scales are the ones the writer stamped."""
    dataset = tiny_dataset(
        "testing/minimal", GRID, steps=6, tmp_path=tmp_path, backend="adios2"
    )

    sample = dataset[0]

    assert dataset.file_path.suffix == ".bp"
    assert sample.input.dists["F"].shape == (9, 4, 4)
    assert sample.target.observables["density"].shape == (1, 1, 4, 4)
    with open_rollout_file(dataset.file_path) as stream:
        stamped = stream.attrs
        assert present(dataset.discretization).spatial.grid == [4, 4]
        assert dataset.characteristic_scales == pytest.approx(
            json.loads(stamped[CHARACTERISTIC_SCALES_ATTR])
        )


@pytest.mark.parametrize("pred_length", [1, 2])
@pytest.mark.parametrize("burst", [False, True], ids=["dense", "burst"])
def test_an_adios2_rollout_gives_the_dataset_an_hdf5_one_does(
    tmp_path: Path, burst: bool, pred_length: int
) -> None:
    """One layout, whichever backend wrote the run: the same frames (the initial
    condition outside them), so the same samples in the same layout, and the same
    initial condition."""
    io = {"save_every_n": 4, "save_burst": 2} if burst else None
    datasets = {}
    for backend in ("hdf5", "adios2"):
        path = written_rollout(
            "testing/minimal",
            GRID,
            tmp_path=tmp_path / backend,
            steps=16,
            backend=backend,
            io=io,
        )
        datasets[backend] = rollout_dataset(
            path,
            pred_length=pred_length,
            input_dists=["F"],
            target_dists=["F"],
        )
    h5, bp = datasets["hdf5"], datasets["adios2"]

    assert len(bp) == len(h5)
    for index in range(len(h5)):
        want, got = h5[index], bp[index]
        for side in ("input", "target"):
            for partition in ("dists", "observables"):
                expected = getattr(getattr(want, side), partition)
                actual = getattr(getattr(got, side), partition)
                assert actual.keys() == expected.keys()
                for key, value in expected.items():
                    assert actual[key].shape == value.shape, (side, key)
                    torch.testing.assert_close(
                        actual[key], value, rtol=1e-12, atol=1e-14
                    )


def test_a_shallow_water_rollout_is_read_by_its_height(tmp_path: Path) -> None:
    """The sample layout is read from the conserved scalar the file holds, which for
    shallow water is ``height``: there is no ``density``."""
    path = written_rollout("testing/minimal_swe", tmp_path=tmp_path, steps=FRAMES)

    dataset = rollout_dataset(
        path, input_observables=["height"], target_observables=["height"]
    )

    assert len(dataset) == FRAMES - 1
    assert dataset[0].input.observables["height"].shape == (1, 48, 48)


@pytest.mark.parametrize(
    ("case", "grid", "dists"),
    [
        ("sod/lbm_1d", [64], ("F",)),
        ("testing/minimal", [6, 4], ("F",)),
        ("taylor_green_vortex/Re-1600_Ma-1en1_3d", [8, 8, 8], ("F",)),
        ("mhd/orszag_tang_vortex", [16, 16], ("F", "Gmag")),
    ],
    ids=["1d", "2d", "3d", "stacked-mhd"],
)
def test_the_spatial_layout_is_the_grid_the_file_records(
    tmp_path: Path, case: str, grid: list[int], dists: tuple[str, ...]
) -> None:
    path = written_rollout(
        case, f"case.discretization.spatial.grid={grid}", tmp_path=tmp_path, steps=3
    )

    dataset = rollout_dataset(
        path,
        input_dists=dists,
        input_observables=("density",),
        target_dists=dists,
        target_observables=("density",),
    )

    assert dataset.spatial_shape == tuple(grid)
    assert dataset.N_spatial_dims == len(grid)
    assert dataset[0].input.observables["density"].shape == (1, *grid)


# ---- reconstructing an equilibrium that was not recorded ------------------------------


def test_a_missing_equilibrium_with_no_closure_to_rebuild_it_asks_to_record_it(
    rollout_without_equilibria: Path,
) -> None:
    with pytest.raises(KeyError, match="io.record_equilibria=true"):
        rollout_dataset(
            rollout_without_equilibria,
            is_temporal=False,
            input_dists=["F"],
            input_observables="all",
            target_dists=["Feq"],
            target_observables="all",
        )


@pytest.mark.parametrize(
    ("is_temporal", "model_type", "target_observables", "observables", "expected"),
    [
        (True, "solver", "all", (), {"density", "velocity", "temperature"}),
        (
            False,
            "learned_closure",
            [],
            ("density", "velocity", "temperature"),
            {"density", "velocity", "temperature", "time", "time_index"},
        ),
    ],
    ids=["all-observables", "empty-target-observables"],
)
def test_a_missing_equilibrium_is_deferred_and_its_observables_are_loaded(
    rollout_without_equilibria: Path,
    is_temporal: bool,
    model_type: ModelType,
    target_observables: str | list[str],
    observables: tuple[str, ...],
    expected: set[str],
) -> None:
    """Given a closure to rebuild it with, the dataset leaves ``Feq`` out of the sample
    and loads the observables it is rebuilt from, even when ``target_observables`` is
    empty."""
    dataset = rollout_dataset(
        rollout_without_equilibria,
        is_temporal=is_temporal,
        model_type=model_type,
        input_dists=["F"],
        input_observables=["density", "velocity"],
        target_dists=["Feq"],
        target_observables=target_observables,
        reconstruction_configs=RECONSTRUCT_FEQ,
        reconstruction_observables=observables,
    )

    sample = dataset[0]

    assert dataset.reconstructed_target_dists == ["Feq"]
    assert sample.target.dists == {}
    assert set(sample.target.observables) >= expected


# ---- obstacles ------------------------------------------------------------------------


def test_the_fluid_mask_of_a_frame_is_that_of_the_geometry_it_was_recorded_with(
    tmp_path: Path,
) -> None:
    """
    The cylinder of ``cylinder_radius_ramp`` grows; the frame's mask follows it.

    The run records no ``obstacles/fluid_mask``: the dataset reads the geometry of the
    file.
    """
    path = written_rollout("motion/cylinder_radius_ramp", tmp_path=tmp_path, steps=6)
    dataset = rollout_dataset(
        path,
        input_dists=None,
        input_observables=["density"],
        input_obstacles=["fluid_mask"],
        target_dists=None,
        target_observables=["density"],
        target_obstacles=["fluid_mask"],
    )
    with h5py.File(path, "r") as f:
        assert "obstacles/fluid_mask" not in f
    with GroupedRolloutReader.open(path) as reader:
        history = reader.read_geometry_history()
        recorded = np.stack([history.at(slot).fluid for slot in range(6)], axis=-1)
        assert "fluid_mask" in reader.meta().contents.obstacles

    mask_2 = dataset[2].input.obstacles["fluid_mask"]
    mask_4 = dataset[4].input.obstacles["fluid_mask"]

    spatial = recorded.shape[:2]
    assert mask_2.shape == (1, *spatial)
    np.testing.assert_array_equal(mask_2[0].numpy() > 0, recorded[..., 2] > 0)
    np.testing.assert_array_equal(mask_4[0].numpy() > 0, recorded[..., 4] > 0)
    assert not torch.equal(mask_2, mask_4)

    targets = dataset[2].target.obstacles["fluid_mask"]
    assert targets.shape == (1, 1, *spatial)
    np.testing.assert_array_equal(targets[0, 0].numpy() > 0, recorded[..., 3] > 0)


def test_an_obstacle_at_rest_gives_every_frame_the_fluid_cells_of_its_geometry(
    tmp_path: Path,
) -> None:
    path = written_rollout(
        "flow_around_objects/cylinder",
        "case.discretization.spatial.grid=[24,16]",
        "case.obstacles.0.center={cell:[12,8]}",
        "case.obstacles.0.radius=4",
        tmp_path=tmp_path,
        steps=4,
    )
    dataset = rollout_dataset(
        path,
        input_dists=None,
        input_observables=["density"],
        input_obstacles=["fluid_mask"],
        target_dists=None,
        target_observables=["density"],
    )
    with h5py.File(path, "r") as f:
        fluid = np.asarray(f["geometry/masks/fluid"][()], dtype=bool)

    assert not fluid.all()
    for index in (0, len(dataset) - 1):
        mask = dataset[index].input.obstacles["fluid_mask"]
        assert mask.shape == (1, 24, 16)
        np.testing.assert_array_equal(mask[0].numpy() > 0, fluid)


# ---- which samples there are ----------------------------------------------------------


@pytest.mark.property
@given(spec=st_k.sampling_specs(), where=st_k.seeds())
def test_samples_tile_the_time_axis_up_to_the_horizon(
    rollout: Path, spec: st_k.SamplingSpec, where: int
) -> None:
    """A dataset has one sample per input frame that still has ``pred_length`` frames
    after it: the first starts at frame 0, the last ends on the file's last frame, and
    the targets of any sample sit 1..pred_length frames ahead, the last at the horizon."""
    dataset = rollout_dataset(
        rollout,
        pred_length=spec.pred_length,
        n_targets=spec.n_targets,
        temporal_sampling=spec.temporal_sampling,
    )
    clock = _frames(rollout, "time/time_index")

    assert len(dataset) == FRAMES - spec.pred_length
    first, last = dataset[0], dataset[len(dataset) - 1]
    assert int(first.input.observables["time_index"][0]) == clock[0]
    assert (
        int(last.target.observables["time_index"][..., -1].reshape(-1)[-1]) == clock[-1]
    )
    sample = dataset[where % len(dataset)]
    ahead = (
        sample.target.observables["time_index"].reshape(-1)
        - sample.input.observables["time_index"].reshape(-1)[0]
    ).tolist()
    assert ahead == sorted(set(ahead))
    assert ahead[0] > 0
    assert ahead[-1] == spec.pred_length


@pytest.mark.parametrize(
    ("pred_length", "n_targets", "sampling"),
    [
        (1, None, "linear"),
        (5, None, "linear"),
        (10, 3, "linear"),
        (10, 3, "logarithmic"),
        (12, 5, "logarithmic"),
    ],
)
def test_a_dataset_serves_targets_at_increasing_steps_ending_at_the_horizon(
    tmp_path: Path,
    pred_length: int,
    n_targets: int | None,
    sampling: Literal["linear", "logarithmic"],
) -> None:
    """Whatever the (horizon, targets, spacing), the target steps ahead of the input are
    positive, strictly increasing, and the last is the horizon; all of them when the
    targets cover the horizon."""
    dataset = tiny_dataset(
        "testing/minimal",
        "case.discretization.spatial.grid=[8,8]",
        steps=40,
        tmp_path=tmp_path,
        pred_length=pred_length,
        n_targets=n_targets,
        temporal_sampling=sampling,
    )
    sample = dataset[0]

    ahead = (
        sample.target.observables["time_index"].reshape(-1)
        - sample.input.observables["time_index"].reshape(-1)[0]
    ).tolist()

    assert ahead == sorted(set(ahead))
    assert ahead[0] > 0
    assert ahead[-1] == pred_length
    assert len(ahead) == min(n_targets or pred_length, pred_length)


def test_the_target_of_the_first_sample_is_one_frame_after_its_input(
    rollout: Path,
) -> None:
    dataset = rollout_dataset(rollout, input_dists=None, target_dists=None)

    sample = dataset[0]

    clock = _frames(rollout, "time/time")
    assert float(sample.input.observables["time"][0]) == clock[0]
    assert float(sample.target.observables["time"][0, 0]) == clock[1]


def test_a_thinned_rollout_is_read_over_its_recorded_frames_only(
    thinned_rollout: Path,
) -> None:
    """Unrecorded slots are not frames: every sample is finite, and a target is the
    next recorded frame after its input."""
    clock = _frames(thinned_rollout, "time/time_index")
    recorded = np.flatnonzero(np.isfinite(clock))
    density = _frames(thinned_rollout, "observables/density")
    assert len(recorded) < FRAMES
    dataset = rollout_dataset(
        thinned_rollout, input_dists=None, target_dists=None, pred_length=1
    )

    samples = [dataset[i] for i in range(len(dataset))]

    assert len(dataset) == len(recorded) - 1
    for i, sample in enumerate(samples):
        assert int(sample.input.observables["time_index"][0]) == clock[recorded[i]]
        assert (
            int(sample.target.observables["time_index"][0, 0]) == clock[recorded[i + 1]]
        )
        np.testing.assert_array_equal(
            sample.input.observables["density"].numpy(), density[0, :, recorded[i]]
        )
        assert torch.isfinite(sample.target.observables["density"]).all()


def test_a_model_that_maps_a_fixed_number_of_steps_is_given_only_pairs_that_span_them(
    thinned_rollout: Path,
) -> None:
    """Steps 1, 3, 6, ..., 39, 40 are recorded: the pairs (1, 3) and (39, 40) are not
    three steps apart."""
    everything = rollout_dataset(thinned_rollout, pred_length=1)
    spanning = rollout_dataset(thinned_rollout, pred_length=1, step_spacing=3)

    steps = spanning.recorded_steps
    assert len(everything) == len(steps) - 1
    assert len(spanning) == len(steps) - 3
    for i in range(len(spanning)):
        sample = spanning[i]
        ahead = sample.target.observables["time_index"][0, 0]
        assert int(ahead - sample.input.observables["time_index"][0]) == 3


def test_a_spacing_no_pair_of_the_rollout_spans_is_refused(
    thinned_rollout: Path,
) -> None:
    with pytest.raises(ValueError, match="4 solver steps ahead.*io.save_every_n=4"):
        rollout_dataset(thinned_rollout, pred_length=1, step_spacing=4)


_STABILIZER: dict[str, Any] = {
    "model_type": "stabilizer",
    "is_temporal": False,
    "input_dists": ["F"],
    "input_observables": ["density"],
    "target_dists": ["Feq"],
    "target_observables": [],
}


def test_a_stabilizer_dataset_of_a_burst_rollout_pairs_each_step_with_the_next(
    burst_rollout: Path,
) -> None:
    """A label belongs to the step after its input: only the frames a burst records next
    to each other make a sample."""
    dataset = rollout_dataset(burst_rollout, **_STABILIZER)

    steps = [
        (
            int(dataset[i].input.observables["time_index"][0]),
            int(dataset[i].target.observables["time_index"][0]),
        )
        for i in range(len(dataset))
    ]

    assert steps == [(s, s + 1) for s in range(4, FRAMES, 5)]


def test_a_stabilizer_dataset_of_a_thinned_rollout_asks_for_bursts(
    tmp_path: Path,
) -> None:
    """Every 3rd step of 36: no two recorded steps are adjacent (the final step, when
    it is not a multiple of the cadence, can be)."""
    thinned = written_rollout(
        "testing/minimal", GRID, tmp_path=tmp_path, steps=36, io={"save_every_n": 3}
    )

    with pytest.raises(ValueError, match="save_burst"):
        rollout_dataset(thinned, **_STABILIZER)


def test_min_time_index_skips_the_early_frames_of_a_stabilizer_dataset(
    rollout: Path,
) -> None:
    """A stabilizer sample at input ``t`` supervises ``t + 1``: the samples start at
    ``min_time_index`` and stop one frame early, so the last target is in the file."""
    dataset = rollout_dataset(
        rollout,
        model_type="stabilizer",
        is_temporal=False,
        min_time_index=2,
        input_dists=["F"],
        input_observables=["density"],
        target_dists=["Feq"],
        target_observables=[],
    )
    clock = _frames(rollout, "time/time_index")

    assert dataset.idx_ti == 2
    assert len(dataset) == FRAMES - 2 - 1
    first, last = dataset[0], dataset[len(dataset) - 1]
    assert int(first.input.observables["time_index"][0]) == clock[2]
    assert int(first.target.observables["time_index"][0]) == clock[3]
    assert int(last.input.observables["time_index"][0]) == clock[FRAMES - 2]
    assert int(last.target.observables["time_index"][0]) == clock[FRAMES - 1]


def test_min_time_index_of_a_thinned_rollout_is_a_slot_of_the_file(
    thinned_rollout: Path,
) -> None:
    """The first sample is the first recorded slot at or after ``min_time_index``."""
    recorded = np.flatnonzero(np.isfinite(_frames(thinned_rollout, "time/time_index")))
    floor = int(recorded[3]) - 1
    dataset = rollout_dataset(
        thinned_rollout,
        model_type="learned_closure",
        is_temporal=False,
        min_time_index=floor,
        input_dists=["F"],
        input_observables=["density"],
        target_dists=["Feq"],
        target_observables=[],
    )

    assert dataset.idx_ti == 3
    first = dataset[0]
    assert (
        int(first.input.observables["time_index"][0])
        == _frames(thinned_rollout, "time/time_index")[recorded[3]]
    )


def test_a_min_time_index_past_the_window_is_refused(rollout: Path) -> None:
    with pytest.raises(ValueError, match="min_time_index"):
        rollout_dataset(
            rollout,
            model_type="stabilizer",
            is_temporal=False,
            min_time_index=FRAMES,
            input_dists=["F"],
            input_observables=["density"],
            target_dists=["Feq"],
            target_observables=[],
        )


# ---- an input window -----------------------------------------------------------------


@pytest.fixture(scope="module")
def evolving_rollout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A run whose every frame differs (the acoustic ``rollout`` above is static, so no
    frame could be told from another)."""
    return written_rollout(
        "testing/minimal_compressible",
        GRID,
        tmp_path=tmp_path_factory.mktemp("neurde_dataset_evolving"),
        steps=FRAMES,
    )


@pytest.fixture(scope="module")
def evolving_thinned_rollout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return written_rollout(
        "testing/minimal_compressible",
        GRID,
        tmp_path=tmp_path_factory.mktemp("neurde_dataset_evolving_thinned"),
        steps=FRAMES,
        io={"save_every_n": 3},
    )


def test_an_input_window_adds_the_earlier_frames_of_every_input(
    evolving_rollout: Path,
) -> None:
    """Frame ``t - lag * stride`` of each input population and observable, under its
    ``<name>_lag<lag>``; before the file starts the window repeats the first frame."""
    dataset = rollout_dataset(
        evolving_rollout,
        model_type="surrogate",
        input_dists=["F"],
        input_observables=["density"],
        target_dists=["F"],
        target_observables=[],
        input_history=3,
        input_history_stride=2,
    )
    populations = _frames(evolving_rollout, "mesoscopic/dists/F")[0]
    density = _frames(evolving_rollout, "observables/density")[0]
    assert len({populations[:, k].tobytes() for k in range(FRAMES)}) == FRAMES

    sample = dataset[5].input
    assert set(sample.dists) == {"F", "F_lag1", "F_lag2"}
    assert {"density", "density_lag1", "density_lag2"} <= set(sample.observables)
    for lag, frame in ((0, 5), (1, 3), (2, 1)):
        suffix = "" if lag == 0 else f"_lag{lag}"
        np.testing.assert_array_equal(
            sample.dists[f"F{suffix}"].numpy(), populations[:, frame]
        )
        np.testing.assert_array_equal(
            sample.observables[f"density{suffix}"].numpy(), density[:, frame]
        )
    early = dataset[1].input
    np.testing.assert_array_equal(early.dists["F_lag2"].numpy(), populations[:, 0])
    np.testing.assert_array_equal(
        early.observables["density_lag2"].numpy(), density[:, 0]
    )


def test_an_input_window_steps_by_recorded_frames_of_a_thinned_rollout(
    evolving_thinned_rollout: Path,
) -> None:
    """The window is made of recorded frames: a stride of one is the previous recorded
    slot, not the previous slot of the time axis."""
    dataset = rollout_dataset(
        evolving_thinned_rollout,
        model_type="surrogate",
        input_dists=["F"],
        input_observables=[],
        target_dists=["F"],
        target_observables=[],
        input_history=2,
    )
    recorded = np.flatnonzero(
        np.isfinite(_frames(evolving_thinned_rollout, "time/time_index"))
    )
    populations = _frames(evolving_thinned_rollout, "mesoscopic/dists/F")[0]

    sample = dataset[3].input
    np.testing.assert_array_equal(
        sample.dists["F_lag1"].numpy(), populations[:, recorded[2]]
    )


def test_a_window_shorter_than_one_frame_is_refused(rollout: Path) -> None:
    with pytest.raises(ValueError, match="input_history"):
        rollout_dataset(rollout, model_type="surrogate", input_history=0)


# ---- a file of several trajectories ---------------------------------------------------

TRAJECTORIES = 4
TRAJECTORY_OFFSET = 1000.0


@pytest.fixture(scope="module")
def batched_rollout(rollout: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The rollout with ``TRAJECTORIES`` trajectories on its batch axis: trajectory
    ``b`` is the recorded one plus ``b * TRAJECTORY_OFFSET`` in every field."""
    path = tmp_path_factory.mktemp("neurde_dataset_batched") / rollout.name
    shutil.copy(rollout, path)
    with h5py.File(path, "r+") as handle:
        names: list[str] = []
        handle.visititems(
            lambda name, node: (
                names.append(name)
                if isinstance(node, h5py.Dataset)
                and name.startswith(("observables/", "mesoscopic/"))
                else None
            )
        )
        for name in names:
            recorded = handle[name][()]
            attrs = dict(handle[name].attrs)
            del handle[name]
            stacked = np.concatenate(
                [recorded + b * TRAJECTORY_OFFSET for b in range(TRAJECTORIES)]
            )
            handle.create_dataset(name, data=stacked).attrs.update(attrs)
    return path


@pytest.mark.parametrize(
    ("data_range", "trajectories"),
    [((0.0, 0.5), [0, 1]), ((0.5, 1.0), [2, 3]), ((0.25, 0.75), [1, 2])],
)
def test_a_range_of_a_batched_file_selects_whole_trajectories(
    batched_rollout: Path, data_range: tuple[float, float], trajectories: list[int]
) -> None:
    """The range splits the batch axis and keeps every trajectory whole in time: the
    window it cut used to come back as pairs, which the dataset could not unpack."""
    dataset = rollout_dataset(batched_rollout, data_range=data_range)
    first_frame = _frames(batched_rollout, "observables/density")[0, 0, 0]

    assert len(dataset) == len(trajectories) * (FRAMES - 1)
    seen = {
        round(
            float(dataset[index].input.observables["density"].flatten()[0])
            - float(first_frame.flatten()[0])
        )
        for index in range(0, len(dataset), FRAMES - 1)
    }
    assert seen == {int(b * TRAJECTORY_OFFSET) for b in trajectories}


PERIODIC = "taylor_green_vortex/Re-50k_Ma-1en1"


@pytest.fixture(scope="module")
def periodic_rollout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 16 x 16 periodic box of the weakly compressible physics, 6 steps."""
    return written_rollout(
        PERIODIC,
        "case.discretization.spatial.grid=[16,16]",
        tmp_path=tmp_path_factory.mktemp("neurde_dataset_periodic"),
        steps=6,
    )


def _augmented(path: Path, *, is_train: bool):
    return rollout_dataset(
        path,
        is_train=is_train,
        transform=GeometricAugmentation.from_run(
            compose_case(PERIODIC), GeometricAugmentationConfig()
        ),
    )


def test_the_train_split_applies_the_transform_and_the_others_never_do(
    periodic_rollout: Path,
) -> None:
    plain = rollout_dataset(periodic_rollout)
    train = _augmented(periodic_rollout, is_train=True)
    valid = _augmented(periodic_rollout, is_train=False)

    torch.manual_seed(0)
    moved = train[0].input.observables["density"]
    kept = valid[0].input.observables["density"]

    assert train.transform is not None and valid.transform is None
    assert torch.equal(kept, plain[0].input.observables["density"])
    assert not torch.equal(moved, plain[0].input.observables["density"])
    assert sorted(moved.flatten().tolist()) == sorted(kept.flatten().tolist())


def test_a_transformed_sample_keeps_density_the_zeroth_moment_of_its_populations(
    periodic_rollout: Path,
) -> None:
    train = _augmented(periodic_rollout, is_train=True)

    torch.manual_seed(1)
    for index in range(3):
        sample = train[index]
        for bucket in (sample.input, sample.target):
            torch.testing.assert_close(
                bucket.dists["F"].sum(dim=0), bucket.observables["density"].squeeze(0)
            )
