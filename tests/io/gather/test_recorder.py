# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/io/gather/recorder.py`: what the result recorder writes from a rollout.

Rollouts are the ones the production driver wrote (`written_rollout`); the parallel-write
tests build a solver on one rank's slice of a decomposed grid and record from it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from hypothesis import given, settings
from neurde.io.rollout.attrs import (
    CHARACTERISTIC_SCALES_ATTR,
    ROLLOUT_STATUS_ATTR,
    UNITS_ATTR,
)
from neurde.io.rollout.backends.adios2.grouped import load_bp_rollout
from neurde.io.rollout.lattice_metadata import (
    LATTICE_ATTR,
    REFERENCE_SOUND_SPEED_ATTR,
    REFERENCE_TEMPERATURE_ATTR,
)
from neurde.io.rollout.read.bp import read_bp_merged_attributes
from neurde.io.rollout.read.grouped import GroupedRolloutReader
from neurde.simulation.rollout_results import forecast_on
from neurde.utils.cadence import should_record_every_n_step
from tests.support import strategies as st_k
from tests.support.contexts import fixed_time, sharded_domain
from tests.support.externals import single_rank_process_group
from tests.support.fields import uniform_lbm_fields
from tests.support.recorders import file_contents, open_recording, recorder_for
from tests.support.rollout_files import written_rollout
from tests.support.solvers import fresh_solver_for, solver_for

COMPRESSIBLE = "testing/minimal_compressible"
GRID = "case.discretization.spatial.grid=[4,4]"
STEPS = 3


# ---- what a file says about the run: the two backends agree ------------------------


@pytest.fixture(scope="module")
def both_backends(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """The same run written as ``rollout.h5`` and as ``rollout.bp``."""
    root = tmp_path_factory.mktemp("parity")
    return (
        written_rollout(COMPRESSIBLE, GRID, tmp_path=root / "h5", steps=STEPS),
        written_rollout(
            COMPRESSIBLE, GRID, tmp_path=root / "bp", steps=STEPS, backend="adios2"
        ),
    )


@pytest.mark.parametrize(
    "attribute",
    [
        UNITS_ATTR,
        CHARACTERISTIC_SCALES_ATTR,
        LATTICE_ATTR,
        REFERENCE_SOUND_SPEED_ATTR,
        REFERENCE_TEMPERATURE_ATTR,
    ],
)
def test_a_bp_file_carries_the_attributes_the_h5_file_does(
    both_backends: tuple[Path, Path], attribute: str
) -> None:
    h5_path, bp_path = both_backends
    with h5py.File(h5_path, "r") as f:
        h5_value = f.attrs[attribute]
    bp_value = read_bp_merged_attributes(str(bp_path))[attribute]

    if attribute in (UNITS_ATTR, CHARACTERISTIC_SCALES_ATTR, LATTICE_ATTR):
        assert json.loads(bp_value).keys() == json.loads(h5_value).keys()
    else:
        assert float(bp_value) == float(h5_value)


@pytest.mark.parametrize(
    "variable",
    ["observables/density", "observables/velocity", "mesoscopic/dists/F"],
)
def test_a_bp_file_holds_the_values_the_h5_file_does(
    both_backends: tuple[Path, Path], variable: str
) -> None:
    """Every variable, vector ones included, lands in the same order on both backends,
    and so does its initial condition, in the same group."""
    h5_path, bp_path = both_backends
    bp = load_bp_rollout(bp_path)
    with h5py.File(h5_path, "r") as f:
        for path in (variable, f"initial_conditions/{variable}"):
            assert bp[path].shape == f[path].shape
            np.testing.assert_array_equal(bp[path][...], f[path][...])


def test_a_bp_file_names_its_case_as_the_h5_file_does(
    both_backends: tuple[Path, Path],
) -> None:
    h5_path, bp_path = both_backends
    with h5py.File(h5_path, "r") as f:
        h5_case = {key: str(f.attrs[key]) for key in ("group", "case_id")}
    bp_attrs = read_bp_merged_attributes(str(bp_path))

    assert {key: bp_attrs[key] for key in h5_case} == h5_case


def test_a_bp_file_carries_the_discretization_the_h5_file_does(
    both_backends: tuple[Path, Path],
) -> None:
    _, bp_path = both_backends
    assert "discretization" in read_bp_merged_attributes(str(bp_path))


def test_a_bp_file_says_how_its_rollout_ended_as_the_h5_file_does(
    both_backends: tuple[Path, Path],
) -> None:
    h5_path, bp_path = both_backends
    with h5py.File(h5_path, "r") as f:
        h5_status = {k: v for k, v in f.attrs.items() if k.startswith("neurde_rollout")}
    bp_status = {
        k: v
        for k, v in read_bp_merged_attributes(str(bp_path)).items()
        if k.startswith("neurde_rollout")
    }

    assert h5_status[ROLLOUT_STATUS_ATTR] == "complete"
    assert {k: str(v) for k, v in h5_status.items()} == bp_status


@pytest.mark.parametrize("backend", ["hdf5", "adios2"])
def test_an_aborted_rollout_closes_its_output_on_either_backend(
    tmp_path: Path, backend: str
) -> None:
    solver = solver_for(COMPRESSIBLE, GRID)
    fields = uniform_lbm_fields(solver, temperature=1.0)
    recorder = recorder_for(solver, {"backend": backend})
    suffix = {"hdf5": ".h5", "adios2": ".bp"}[backend]
    path = open_recording(
        solver, recorder, fields, path=tmp_path / f"abort{suffix}", pred_length=2
    )
    assert recorder.backend is not None
    assert recorder.backend.is_open

    recorder.abort_rollout_recording(status="failed")

    assert not recorder.backend.is_open
    assert path.exists()


@pytest.mark.parametrize(("backend", "suffix"), [("hdf5", ".h5"), ("adios2", ".bp")])
def test_the_io_block_chooses_the_backend_that_writes_the_file(
    tmp_path: Path, backend: str, suffix: str
) -> None:
    solver = solver_for(COMPRESSIBLE, GRID)
    recorder = recorder_for(solver, {"backend": backend})

    contents = file_contents(solver, uniform_lbm_fields(solver, temperature=1.0))
    opened = recorder.make_output_file(
        contents.pop("initial"),
        tmp_path,
        None,
        2,
        torch.device("cpu"),
        io_config=recorder.io_config,
        output_path=tmp_path / f"run{suffix}",
        **contents,
    )

    assert recorder.backend_name == backend
    assert opened is not None
    assert opened == str(tmp_path / f"run{suffix}")
    recorder.merge_save_results()


@pytest.mark.parametrize(
    ("suffix", "backend"), [(".h5", "hdf5"), (".bp", "adios2")], ids=["h5", "bp"]
)
def test_the_auto_backend_records_with_the_backend_of_the_output_suffix(
    tmp_path: Path, suffix: str, backend: str
) -> None:
    solver = solver_for(COMPRESSIBLE, GRID)
    recorder = recorder_for(solver, {"backend": "auto"})
    recorder.configure_time_axis_session(
        fixed_time(2), recorder.io_config, reserved=2, max_steps=2
    )

    contents = file_contents(solver, uniform_lbm_fields(solver, temperature=1.0))
    opened = recorder.make_output_file(
        contents.pop("initial"),
        tmp_path,
        None,
        2,
        torch.device("cpu"),
        io_config=recorder.io_config,
        output_path=tmp_path / f"run{suffix}",
        **contents,
    )

    assert recorder.backend_name == backend
    assert opened == str(tmp_path / f"run{suffix}")
    recorder.merge_save_results()


# ---- the recording policy: which populations reach the file ----------------------


def _dist_names(path: Path) -> set[str]:
    with GroupedRolloutReader.open(path) as reader:
        return set(reader.meta().fields("dists"))


@pytest.mark.parametrize("backend", ["hdf5", "adios2"])
@pytest.mark.parametrize(
    ("record_equilibria", "expected"),
    [(False, {"F", "G"}), (True, {"F", "Feq", "G", "Geq"})],
    ids=["equilibria_off", "equilibria_on"],
)
def test_equilibrium_distributions_are_recorded_only_when_asked(
    tmp_path: Path, backend: str, record_equilibria: bool, expected: set[str]
) -> None:
    path = written_rollout(
        COMPRESSIBLE,
        GRID,
        tmp_path=tmp_path,
        steps=STEPS,
        backend=backend,
        io={"record_equilibria": record_equilibria},
    )

    assert _dist_names(path) == expected


def test_a_run_that_leaves_equilibria_out_still_records_its_mesoscopic_scalars(
    tmp_path: Path,
) -> None:
    path = written_rollout(
        COMPRESSIBLE,
        GRID,
        tmp_path=tmp_path,
        steps=STEPS,
        io={"record_equilibria": False},
    )

    with h5py.File(path, "r") as f:
        assert "stability_scale" in f["mesoscopic"]
        assert "Feq" not in f["mesoscopic/dists"]


@pytest.mark.parametrize("async_writer", [True, False], ids=["async", "sync"])
def test_the_equilibrium_policy_holds_on_the_async_path_too(
    tmp_path: Path, async_writer: bool
) -> None:
    path = written_rollout(
        COMPRESSIBLE,
        GRID,
        tmp_path=tmp_path,
        steps=STEPS,
        io={
            "async_writer": async_writer,
            "save_every_n": 2,
            "record_equilibria": False,
        },
    )

    assert _dist_names(path) == {"F", "G"}


def test_the_in_memory_forecast_keeps_the_equilibria_a_file_would_leave_out() -> None:
    """
    ``record_equilibria`` is a policy for what is written to disk.

    The forecast tape a
    loss or an eval compares to its targets is what the model predicted: it holds
    ``Feq`` / ``Geq`` whether or not a rollout file would.
    """
    solver = fresh_solver_for(COMPRESSIBLE, GRID, "io.record_equilibria=false")
    fields = uniform_lbm_fields(solver, temperature=1.0)

    dists, _ = forecast_on(
        solver(
            fields,
            pred_length=2,
            save_results=False,
            record_forecast=True,
            record_forecast_steps=[2],
        )
    )

    assert {"F", "G", "Feq", "Geq"} <= set(dists)
    # On the tape, with the recorded step's axis, not the live carrier's last state.
    assert dists["Feq"].shape == dists["F"].shape
    assert dists["Geq"].shape == dists["G"].shape


# ---- chunking and rank-owned writes -------------------------------------------------


@pytest.mark.property
@settings(max_examples=6)
@given(cadence=st_k.save_cadences(maximum=STEPS))
def test_a_thinned_rollout_allocates_one_chunk_per_recorded_frame(
    cadence: int,
) -> None:
    """A frame is a chunk, so the slots a thinned rollout skips take no space: with a
    chunk spanning ``cadence`` slots every frame would allocate its neighbours too."""
    import tempfile

    recorded = sum(
        should_record_every_n_step(step, cadence, force_final=step == STEPS)
        for step in range(1, STEPS + 1)
    )
    with tempfile.TemporaryDirectory() as directory:
        path = written_rollout(
            "testing/minimal",
            GRID,
            tmp_path=Path(directory),
            steps=STEPS,
            io={"save_every_n": cadence},
        )
        with h5py.File(path, "r") as f:
            for name in ("observables/density", "mesoscopic/dists/F"):
                assert f[name].chunks[2] == 1
                assert f[name].id.get_num_chunks() == recorded


def test_a_burst_records_consecutive_steps_before_each_save(tmp_path: Path) -> None:
    path = written_rollout(
        "testing/minimal",
        GRID,
        tmp_path=tmp_path,
        steps=20,
        io={"save_every_n": 5, "save_burst": 2},
    )

    with h5py.File(path, "r") as f:
        index = f["time/time_index"][()]
        assert np.flatnonzero(np.isfinite(index)).tolist() == [
            0,
            3,
            4,
            8,
            9,
            13,
            14,
            18,
            19,
        ]
        assert index[np.isfinite(index)].tolist() == [1, 4, 5, 9, 10, 14, 15, 19, 20]
        assert f["observables/density"].id.get_num_chunks() == 9


def test_a_save_cadence_longer_than_the_run_still_creates_the_file(
    tmp_path: Path,
) -> None:
    path = written_rollout(
        "testing/minimal", GRID, tmp_path=tmp_path, steps=STEPS, io={"save_every_n": 5}
    )
    assert path.is_file()


# Slab 4 x 2 on two ranks cut along x: rank 1 owns rows 2..3.
GLOBAL, MESH = [4, 2], (2, 1)


def test_a_rank_creates_the_global_dataset_for_its_local_slab(tmp_path: Path) -> None:
    with single_rank_process_group():
        solver = fresh_solver_for(
            COMPRESSIBLE,
            "case.discretization.spatial.grid=[4,2]",
            domain=sharded_domain(GLOBAL, mesh_shape=MESH, rank=1),
        )
        fields = uniform_lbm_fields(solver, temperature=1.0)
        assert fields.observables["density"].shape[-2:] == (2, 2)
        recorder = recorder_for(solver)
        path = open_recording(
            solver, recorder, fields, path=tmp_path / "rank1.h5", pred_length=2
        )
        recorder.merge_save_results()

    with h5py.File(path, "r") as f:
        assert f["observables/density"].shape == (1, 1, 2, 4, 2)
        assert f["mesoscopic/dists/F"].shape == (1, 9, 2, 4, 2)


def test_a_rank_writes_only_the_hyperslab_it_owns(tmp_path: Path) -> None:
    with single_rank_process_group():
        solver = fresh_solver_for(
            COMPRESSIBLE,
            "case.discretization.spatial.grid=[4,2]",
            domain=sharded_domain(GLOBAL, mesh_shape=MESH, rank=1),
        )
        fields = uniform_lbm_fields(solver, density=2.0, temperature=1.0)
        recorder = recorder_for(solver, {"use_fill_value": True})
        path = open_recording(
            solver, recorder, fields, path=tmp_path / "rank1.h5", pred_length=1
        )
        recorder.record_results(1, fields.for_recording(), 1)
        recorder.merge_save_results()

    with h5py.File(path, "r") as f:
        slab = f["observables/density"][0, 0, 0]
    assert np.isnan(slab[:2, :]).all()
    assert np.allclose(slab[2:, :], 2.0)


@pytest.mark.property
@settings(max_examples=6)
@given(rows=st_k.finite_floats(4.0, 11.0), mesh=st_k.save_cadences(maximum=3))
def test_a_sharded_axis_is_chunked_by_the_ceiling_of_its_share(
    rows: float, mesh: int
) -> None:
    """The spatial chunk of a sharded axis is ``ceil(global / mesh)`` cells."""
    import tempfile

    n = int(rows)
    with single_rank_process_group(), tempfile.TemporaryDirectory() as directory:
        solver = fresh_solver_for(
            COMPRESSIBLE,
            f"case.discretization.spatial.grid=[{n},2]",
            domain=sharded_domain([n, 2], mesh_shape=(mesh, 1), rank=0),
        )
        fields = uniform_lbm_fields(solver, temperature=1.0)
        recorder = recorder_for(solver)
        path = open_recording(
            solver, recorder, fields, path=Path(directory) / "x.h5", pred_length=2
        )
        recorder.merge_save_results()
        with h5py.File(path, "r") as f:
            chunks = f["observables/density"].chunks

    assert chunks[3] == math.ceil(n / mesh)


# ---- what a real rollout lays down: groups, time axis, initial conditions -----------


@pytest.fixture(scope="module")
def longer_rollout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The same run as ``both_backends`` carried two steps further."""
    return written_rollout(
        COMPRESSIBLE,
        GRID,
        tmp_path=tmp_path_factory.mktemp("longer"),
        steps=STEPS + 2,
    )


def test_a_rollout_file_has_a_group_per_kind_of_leaf_and_a_slot_per_step(
    both_backends: tuple[Path, Path],
) -> None:
    with h5py.File(both_backends[0], "r") as f:
        assert {"observables", "mesoscopic", "time", "initial_conditions"} <= set(
            f.keys()
        )
        assert isinstance(f["mesoscopic/dists"], h5py.Group)
        # Spatial leaves: (batch, channels, time, x, y); the time axis has exactly
        # one slot per step, no more.
        assert f["observables/density"].shape == (1, 1, STEPS, 4, 4)
        assert f["observables/velocity"].shape == (1, 2, STEPS, 4, 4)
        assert f["mesoscopic/dists/F"].shape == (1, 9, STEPS, 4, 4)
        # Scalars of the clock are one value per step.
        assert f["time/time"].shape == (STEPS,)
        assert f["time/time_index"].shape == (STEPS,)


def test_the_initial_conditions_hold_one_slot_of_every_recorded_leaf(
    both_backends: tuple[Path, Path],
) -> None:
    with h5py.File(both_backends[0], "r") as f:
        for group in ("observables", "mesoscopic/dists", "time"):
            recorded = set(f[group].keys())
            initial = f[f"initial_conditions/{group}"]
            assert recorded <= set(initial.keys()), group
            for name in recorded:
                dataset = f[f"{group}/{name}"]
                time_axis = 0 if dataset.ndim == 1 else 2
                assert initial[name].shape[time_axis] == 1, f"{group}/{name}"


@pytest.mark.parametrize(
    "dataset", ["observables/density", "mesoscopic/dists/F", "time/time"]
)
def test_a_step_lands_at_its_own_slot_whatever_the_length_of_the_run(
    both_backends: tuple[Path, Path], longer_rollout: Path, dataset: str
) -> None:
    """Appending along the time axis is order-preserving: the shorter run's slots are
    the first slots of the longer run of the same case."""
    with (
        h5py.File(both_backends[0], "r") as short,
        h5py.File(longer_rollout, "r") as long,
    ):
        shorter_slots = short[dataset][...]
        longer_slots = long[dataset][...]

    time_axis = 0 if shorter_slots.ndim == 1 else 2
    assert longer_slots.shape[time_axis] == STEPS + 2
    np.testing.assert_array_equal(
        longer_slots.take(range(STEPS), axis=time_axis), shorter_slots
    )


def test_a_rollout_that_saves_results_needs_an_output_path(tmp_path: Path) -> None:
    solver = solver_for(COMPRESSIBLE, GRID)
    recorder = recorder_for(solver, {})

    with pytest.raises(ValueError, match="output_path"):
        contents = file_contents(solver, uniform_lbm_fields(solver, temperature=1.0))
        recorder.make_output_file(
            contents.pop("initial"),
            tmp_path,
            None,
            2,
            torch.device("cpu"),
            io_config=recorder.io_config,
            **contents,
        )
