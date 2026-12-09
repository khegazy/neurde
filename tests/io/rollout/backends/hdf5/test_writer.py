# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/io/rollout/backends/hdf5/writer.py`: what the grouped HDF5 writer puts on disk.

Every file here is what the production driver wrote (`written_rollout`) or what the
recorder wrote from a real carrier (`recorder_for`); the layout contract itself, path by
path, is pinned by hand in `tests/io/rollout/test_layout.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import torch
from neurde.fields import Fields
from neurde.fields.recording import RecordingPayload
from neurde.io.rollout.backends.hdf5.grow import expand_rollout_time_axis
from neurde.io.rollout.backends.hdf5.writer import Hdf5Recording
from neurde.simulation.access import kinetic_solver_of
from tests.support.assertions import narrow
from tests.support.contexts import adaptive_time, fixed_time
from tests.support.fields import uniform_lbm_fields
from tests.support.recorders import open_recording, recorder_for
from tests.support.rollout_files import written_rollout
from tests.support.solvers import fresh_solver_for, solver_for

STEPS = 4
SMALL = "case.discretization.spatial.grid=[4,4]"
ROOT_GROUPS = {
    "observables",
    "mesoscopic",
    "time",
    "initial_conditions",
    "geometry",
    "forcing",
    "obstacles",
    "boundary",
    "VTKHDF",
}


def test_a_rollout_file_has_only_groups_from_the_contract_at_its_root(
    tmp_path: Path,
) -> None:
    path = written_rollout("testing/minimal", SMALL, tmp_path=tmp_path, steps=STEPS)

    with h5py.File(path, "r") as f:
        assert all(isinstance(f[key], h5py.Group) for key in f)
        assert set(f) <= ROOT_GROUPS
        assert {"observables", "mesoscopic", "time", "initial_conditions"} <= set(f)
        assert "states" not in f


@pytest.mark.parametrize(
    "dataset",
    ["mesoscopic/dists/F", "observables/density"],
    ids=["population", "observable"],
)
def test_a_step_lands_at_its_group_with_one_slot_per_step(
    tmp_path: Path, dataset: str
) -> None:
    """Main datasets have exactly ``pred_length`` slots; the IC is its own length-1
    slab."""
    path = written_rollout("testing/minimal", SMALL, tmp_path=tmp_path, steps=STEPS)

    with h5py.File(path, "r") as f:
        assert dataset in f
        assert f[dataset].shape[2] == STEPS
        assert f[f"initial_conditions/{dataset}"].shape[2] == 1
        assert not np.isnan(f[dataset][...]).any()
        # Step ``s`` is file index ``s - 1``.
        np.testing.assert_array_equal(
            f["time/time_index"][...], np.arange(1, STEPS + 1)
        )


def test_time_keys_are_written_under_the_time_group(tmp_path: Path) -> None:
    path = written_rollout("testing/minimal", SMALL, tmp_path=tmp_path, steps=STEPS)

    with h5py.File(path, "r") as f:
        assert isinstance(f["time"], h5py.Group)
        assert f["time/time"].shape == (STEPS,)
        assert f["time/time_index"].shape == (STEPS,)
        assert f["initial_conditions/time/time"].shape == (1,)
        assert f["initial_conditions/time/time"][0] == 0.0
        assert "time_index" not in f["observables"]


def test_a_mesoscopic_scalar_is_written_beside_the_distributions(
    tmp_path: Path,
) -> None:
    path = written_rollout(
        "testing/minimal_compressible", SMALL, tmp_path=tmp_path, steps=STEPS
    )

    with h5py.File(path, "r") as f:
        assert "stability_scale" in f["mesoscopic"]
        assert "dists" in f["mesoscopic"]
        assert f["mesoscopic/stability_scale"].shape == (1, 1, STEPS, 4, 4)
        assert np.isfinite(f["mesoscopic/stability_scale"][...]).all()


def test_a_forcing_bag_is_written_to_its_group(tmp_path: Path) -> None:
    path = written_rollout(
        "testing/control_forcing_ramp", SMALL, tmp_path=tmp_path, steps=STEPS
    )

    with h5py.File(path, "r") as f:
        assert f["forcing/rate"].shape == (STEPS,)
        assert np.isfinite(f["forcing/rate"][...]).all()


def test_a_run_with_no_forcing_writes_no_forcing_group(tmp_path: Path) -> None:
    path = written_rollout(
        "testing/minimal_compressible", SMALL, tmp_path=tmp_path, steps=STEPS
    )

    with h5py.File(path, "r") as f:
        assert "forcing" not in f
        assert "states" not in f


def test_the_initial_condition_of_every_bag_the_carrier_holds_is_written(
    tmp_path: Path,
) -> None:
    """Mesoscopic scalars and forcing entries land under ``initial_conditions/``."""
    solver = fresh_solver_for("testing/control_forcing_ramp", SMALL)
    template = uniform_lbm_fields(solver, temperature=1.0 / 3.0)
    fields = Fields.ephemeral(
        dists=dict(template.dists),
        observables=dict(template.observables),
        mesoscopic={"time_scale": torch.tensor(0.42, dtype=torch.float64)},
        forcing={"rate": torch.tensor(7.0, dtype=torch.float64)},
    )
    recorder = recorder_for(solver)

    path = open_recording(
        solver, recorder, fields, path=tmp_path / "ic.h5", pred_length=2
    )
    recorder.merge_save_results()

    with h5py.File(path, "r") as f:
        assert f["initial_conditions/mesoscopic/time_scale"].shape == (1,)
        assert float(f["initial_conditions/mesoscopic/time_scale"][0]) == 0.42
        assert float(f["initial_conditions/forcing/rate"][0]) == 7.0
        assert "F" in f["initial_conditions/mesoscopic/dists"]


def test_a_carrier_without_forcing_or_scalars_writes_no_initial_condition_for_them(
    tmp_path: Path,
) -> None:
    solver = fresh_solver_for("testing/minimal_compressible", SMALL)
    fields = uniform_lbm_fields(solver, temperature=1.0)
    recorder = recorder_for(solver)

    path = open_recording(
        solver, recorder, fields, path=tmp_path / "ic.h5", pred_length=2
    )
    recorder.merge_save_results()

    with h5py.File(path, "r") as f:
        assert "forcing" not in f["initial_conditions"]
        assert set(f["initial_conditions/mesoscopic"]) == {"dists"}


@pytest.mark.parametrize("staging_depth", [0, 1])
def test_snapshots_are_staged_until_every_buffer_set_waits_for_the_writer(
    tmp_path: Path, staging_depth: int
) -> None:
    """A snapshot is staged while a buffer set is free and a plain clone otherwise (the
    writer's queue is never kept waiting for memory), and a released set is staged into
    again; with ``staging_depth`` 0 none is."""
    solver = fresh_solver_for("testing/minimal_compressible", SMALL)
    fields = uniform_lbm_fields(solver, temperature=1.0)
    recorder = recorder_for(
        solver, {"async_writer": False, "staging_depth": staging_depth}
    )
    open_recording(solver, recorder, fields, path=tmp_path / "staged.h5", pred_length=2)
    backend = recorder.backend
    assert backend is not None
    payload = fields.for_recording()

    taken = [backend.snapshot(payload) for _ in range(5)]

    sets = 0 if staging_depth == 0 else 4
    assert [t.staging is not None for t in taken] == [True] * sets + [False] * (
        5 - sets
    )
    if sets:
        taken[0].release_staged()
        assert backend.snapshot(payload).staging is not None


def test_a_payload_entry_that_is_none_or_a_nested_dict_is_not_written(
    tmp_path: Path,
) -> None:
    """The flat bags hold arrays and scalars; anything else is skipped, not stored."""
    solver = fresh_solver_for("testing/control_forcing_ramp", SMALL)
    fields = uniform_lbm_fields(solver, temperature=1.0 / 3.0)
    recorder = recorder_for(solver)
    path = open_recording(
        solver, recorder, fields, path=tmp_path / "bag.h5", pred_length=1
    )
    payload = fields.for_recording()
    forcing: dict[str, Any] = {
        "rate": torch.tensor(0.25, dtype=torch.float64),
        "obstacles": {"x": torch.zeros(1)},
        "missing": None,
    }
    recorder.record_results(
        1,
        RecordingPayload(
            observables=payload.observables,
            mesoscopic=payload.mesoscopic,
            forcing=forcing,
        ),
        1,
    )
    recorder.merge_save_results()

    with h5py.File(path, "r") as f:
        assert float(f["forcing/rate"][0]) == 0.25
        assert set(f["forcing"]) == {"rate"}


def test_the_obstacle_mask_a_run_writes_is_the_one_its_solver_holds(
    tmp_path: Path,
) -> None:
    case = "flow_around_objects/cylinder"
    overrides = (
        "case.discretization.spatial.grid=[24,16]",
        "case.obstacles.0.center={cell:[12,8]}",
        "case.obstacles.0.radius=4",
    )
    path = written_rollout(case, *overrides, tmp_path=tmp_path, steps=2)
    obstacles = kinetic_solver_of(
        solver_for(case, *overrides)
    ).obstacles.case.link_walls

    with h5py.File(path, "r") as f:
        assert "obstacles/fluid_mask" not in f
        stored_fluid = torch.from_numpy(np.asarray(f["geometry/masks/fluid"][()]) > 0)
    assert not stored_fluid.all()
    assert torch.equal(~stored_fluid, obstacles[0].mask)


# ---- expandable time axis ----------------------------------------------------------


def test_an_expandable_dataset_is_created_at_one_slot_and_grows_on_demand(
    tmp_path: Path,
) -> None:
    solver = fresh_solver_for("testing/minimal_compressible", SMALL)
    fields = uniform_lbm_fields(solver, temperature=1.0)
    recorder = recorder_for(
        solver,
        {
            "expandable_time_axis": True,
            "compression": "blosc2",
            "blosc2_cname": "zstd",
            "compression_level": 5,
        },
    )
    recorder.configure_time_axis_session(
        adaptive_time(t_end=0.2), recorder.io_config, reserved=25, max_steps=200_000
    )
    assert recorder.rollout_io.time_axis_expandable

    path = open_recording(
        solver, recorder, fields, path=tmp_path / "grow.h5", pred_length=25
    )
    out = narrow(recorder.backend, Hdf5Recording).file
    assert out is not None
    assert out["observables/density"].shape == (1, 1, 1, 4, 4)
    assert expand_rollout_time_axis(out, 25) > 0
    assert out["observables/density"].shape == (1, 1, 25, 4, 4)
    recorder.merge_save_results()
    assert path.is_file()


def test_the_expandable_flag_follows_the_adaptive_horizon(tmp_path: Path) -> None:
    """Without a ``t_end`` the axis is fixed, whatever ``io`` asks for."""
    solver = solver_for("testing/minimal_compressible", SMALL)
    recorder = recorder_for(solver, {"expandable_time_axis": True})

    recorder.configure_time_axis_session(
        fixed_time(10), recorder.io_config, reserved=10
    )
    assert not recorder.rollout_io.time_axis_expandable

    adaptive = recorder_for(solver, {"expandable_time_axis": True})
    adaptive.configure_time_axis_session(
        adaptive_time(t_end=0.2), adaptive.io_config, reserved=100, max_steps=200_000
    )
    assert adaptive.rollout_io.time_axis_expandable
    assert adaptive.rollout_io.time_axis is not None
    assert adaptive.rollout_io.time_axis.expandable


def test_a_case_with_a_mesh_obstacle_writes_its_geometry_beside_the_masks(
    tmp_path: Path,
) -> None:
    solver = fresh_solver_for(
        "ibm/cylinder_mesh",
        "case.discretization.spatial.grid=[80,80]",
        "case.obstacles.0.translate=[40.0,40.0,0.0]",
    )
    fields = uniform_lbm_fields(solver, temperature=1.0)
    recorder = recorder_for(solver)

    path = open_recording(
        solver, recorder, fields, path=tmp_path / "mesh.h5", pred_length=2
    )
    recorder.merge_save_results()

    with h5py.File(path, "r") as f:
        assert {"fluid", "solid", "blanked"} <= set(f["geometry/masks"])
        assert f["geometry/mesh_0/solid_mask"].shape == (80, 80)
