# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/io/rollout/viz/vtkhdf_sidecar.py`: the ParaView ``/VTKHDF`` view of a rollout.

Every sidecar here is written onto a rollout the production driver wrote (with its own
sidecar switched off), so the arrays it views are the writer's, chunked as the writer
chunks them.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from hypothesis import given, settings
from neurde.config.components.io import IOConfig
from neurde.io.rollout.contract import PARAVIEW_VTKHDF_ROLLOUT_NAME
from neurde.io.rollout.scan import recorded_time_slots
from neurde.io.rollout.viz.vtkhdf_sidecar import (
    RolloutVtkHdfSidecarWriter,
    VtkHdfSidecarConfig,
    vtkhdf_sidecar_config_from_io,
)
from tests.support.rollout_files import (
    interrupted_rollout,
    rollout_copy,
    written_rollout,
)
from tests.support.strategies import save_cadences, step_counts

NO_SIDECAR = {"viz.vtkhdf_sidecar": False}
SOD = ("sod/default", "case.discretization.spatial.grid=[8]")
LBM_2D = ("testing/minimal", "case.discretization.spatial.grid=[6,4]")
FINITE_VOLUME_3D = "testing/finite_volume_3d_uniform"


def _sidecar(path: Path, **options: Any) -> Path | None:
    config = VtkHdfSidecarConfig(**options)
    return RolloutVtkHdfSidecarWriter().write_for_rollout(path, config=config)


@pytest.fixture(scope="module")
def sod_rollout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return written_rollout(
        *SOD, tmp_path=tmp_path_factory.mktemp("sod"), steps=12, io=NO_SIDECAR
    )


@pytest.fixture
def sod_copy(sod_rollout: Path, tmp_path: Path) -> Path:
    return rollout_copy(sod_rollout, tmp_path / "rollout.h5")


# ---- configuration ------------------------------------------------------------------


def test_the_sidecar_is_disabled_unless_io_asks_for_it() -> None:
    assert vtkhdf_sidecar_config_from_io(IOConfig()) is None
    assert (
        vtkhdf_sidecar_config_from_io(IOConfig(viz={"vtkhdf_sidecar": False})) is None
    )


def test_the_viz_settings_of_io_become_the_sidecar_options() -> None:
    config = vtkhdf_sidecar_config_from_io(
        IOConfig(
            viz={
                "vtkhdf_sidecar": True,
                "fields": ["density", "velocity"],
                "time_stride": 2,
            }
        )
    )

    assert config is not None
    assert config.fields == ("density", "velocity")
    assert config.time_stride == 2


# ---- the tree it writes -------------------------------------------------------------


def test_the_sidecar_is_a_paraview_hardlink_of_the_rollout(sod_copy: Path) -> None:
    _sidecar(sod_copy)

    link = sod_copy.with_name(PARAVIEW_VTKHDF_ROLLOUT_NAME)
    assert link.is_file()
    assert link.samefile(sod_copy)
    with h5py.File(link, "r") as f:
        assert "VTKHDF" in f


def test_the_type_and_scalar_attributes_are_fixed_width_ascii(sod_copy: Path) -> None:
    """VTK reads ``Type`` and ``Scalars`` as ASCII strings of exactly their length."""
    _sidecar(sod_copy)

    with h5py.File(sod_copy, "r") as f:
        for group, name, expected in (
            (f["VTKHDF"], "Type", "ImageData"),
            (f["VTKHDF/CellData"], "Scalars", "density"),
        ):
            attr_type = group.attrs.get_id(name).get_type()
            assert attr_type.get_cset() == h5py.h5t.CSET_ASCII
            assert attr_type.get_size() == len(expected)
            assert bytes(group.attrs[name]).decode("ascii") == expected


def test_a_one_dimensional_field_is_a_virtual_view_of_the_observable(
    sod_copy: Path,
) -> None:
    assert _sidecar(sod_copy) == sod_copy

    with h5py.File(sod_copy, "r") as f:
        density = f["VTKHDF/CellData/density"]
        assert density.is_virtual
        assert density.shape == (f["observables/density"].shape[2], 8)
        np.testing.assert_array_equal(density[...], f["observables/density"][0, 0])
        assert f["VTKHDF"].attrs["WholeExtent"].tolist() == [0, 8, 0, 0, 0, 0]
        assert f["VTKHDF"].attrs["Spacing"].shape == (3,)


def test_a_two_dimensional_velocity_is_split_into_components_on_swapped_axes(
    tmp_path: Path,
) -> None:
    path = written_rollout(*LBM_2D, tmp_path=tmp_path, steps=3, io=NO_SIDECAR)

    _sidecar(path, fields=("density", "velocity"))

    with h5py.File(path, "r") as f:
        assert "VTKHDF/CellData/velocity_x" in f
        assert "VTKHDF/CellData/velocity_y" in f
        assert "VTKHDF/CellData/velocity" not in f
        vx = f["VTKHDF/CellData/velocity_x"]
        assert vx.shape == (3, 6, 4)
        np.testing.assert_array_equal(vx[1], f["observables/velocity"][0, 0, 1])
        # VTK ``i`` is the fastest array axis, physical y; ``j`` is physical x.
        assert f["VTKHDF"].attrs["WholeExtent"].tolist() == [0, 4, 0, 6, 0, 0]
        direction = np.asarray(f["VTKHDF"].attrs["Direction"]).reshape(3, 3)
        np.testing.assert_array_equal(
            direction, [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        )


def test_a_three_dimensional_rollout_reverses_the_axes_for_vtk(tmp_path: Path) -> None:
    path = written_rollout(
        FINITE_VOLUME_3D,
        "case.discretization.spatial.grid=[5,4,3]",
        "case.discretization.spatial.length=[1.25,1.0,0.75]",
        tmp_path=tmp_path,
        steps=2,
        io=NO_SIDECAR,
    )

    _sidecar(path, fields=("density", "velocity"))

    with h5py.File(path, "r") as f:
        assert f["VTKHDF/CellData/density"].shape == (2, 5, 4, 3)
        assert f["VTKHDF"].attrs["WholeExtent"].tolist() == [0, 3, 0, 4, 0, 5]
        assert f["VTKHDF"].attrs["Origin"].shape == (3,)
        direction = np.asarray(f["VTKHDF"].attrs["Direction"]).reshape(3, 3)
        np.testing.assert_array_equal(direction, np.eye(3)[::-1])


def test_only_the_requested_fields_are_viewed(sod_copy: Path) -> None:
    _sidecar(sod_copy, fields=("density",))

    with h5py.File(sod_copy, "r") as f:
        assert "VTKHDF/CellData/density" in f
        assert "VTKHDF/CellData/pressure" not in f


@pytest.mark.property
@settings(max_examples=8)
@given(stride=step_counts())
def test_a_time_stride_keeps_every_nth_step_and_its_time(
    sod_rollout: Path, stride: int
) -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = rollout_copy(sod_rollout, Path(directory) / "rollout.h5")
        _sidecar(path, fields=("density",), time_stride=stride)

        with h5py.File(path, "r") as f:
            kept = len(range(0, f["observables/density"].shape[2], stride))
            assert int(f["VTKHDF/Steps"].attrs["NSteps"]) == kept
            np.testing.assert_array_equal(
                f["VTKHDF/Steps/CellDataOffsets/density"][:], np.arange(kept)
            )
            np.testing.assert_array_equal(
                f["VTKHDF/Steps/Values"][:], f["time/time"][::stride]
            )
            np.testing.assert_array_equal(
                f["VTKHDF/CellData/density"][...],
                f["observables/density"][0, 0, ::stride],
            )


@pytest.mark.parametrize(
    ("grid", "steps"),
    [(4, 3), (4, 40), (16, 3)],
    ids=["small", "many_steps", "large_grid"],
)
@pytest.mark.parametrize(
    "wide_chunks", [False, True], ids=["slab_chunks", "wide_chunks"]
)
def test_the_view_covers_every_step_whatever_the_time_chunking_of_the_file(
    tmp_path: Path, grid: int, steps: int, wide_chunks: bool
) -> None:
    """One time slab per chunk or one wide chunk (the file rewritten so): still
    virtual."""
    path = written_rollout(
        "testing/minimal",
        f"case.discretization.spatial.grid=[{grid},{grid}]",
        tmp_path=tmp_path,
        steps=steps,
        io=NO_SIDECAR,
    )
    if wide_chunks:
        with h5py.File(path, "a") as f:
            for name in ("observables/density", "observables/velocity"):
                values = f[name][...]
                del f[name]
                f.create_dataset(
                    name, data=values, chunks=(1, values.shape[1], steps, grid, grid)
                )

    _sidecar(path, fields=("density", "velocity"))

    with h5py.File(path, "r") as f:
        assert f["observables/density"].chunks[2] == (steps if wide_chunks else 1)
        density = f["VTKHDF/CellData/density"]
        assert density.is_virtual
        assert density.shape == (steps, grid, grid)
        assert int(f["VTKHDF/Steps"].attrs["NSteps"]) == steps
        assert f["VTKHDF/Steps/Values"].shape == (steps,)
        last = steps - 1
        np.testing.assert_array_equal(
            density[last], f["observables/density"][0, 0, last]
        )
        np.testing.assert_array_equal(
            f["VTKHDF/CellData/velocity_x"][last], f["observables/velocity"][0, 0, last]
        )


def _assert_view_covers_recorded_slots(path: Path, *, stride: int = 1) -> int:
    """The sidecar of *path* shows exactly its recorded slots; returns how many."""
    with h5py.File(path, "r") as f:
        recorded = np.flatnonzero(np.isfinite(f["time/time_index"][...]))[::stride]
        assert int(f["VTKHDF/Steps"].attrs["NSteps"]) == len(recorded)
        np.testing.assert_array_equal(
            f["VTKHDF/Steps/Values"][...], f["time/time"][...][recorded]
        )
        for view, source in (
            ("density", "observables/density"),
            ("velocity_x", "observables/velocity"),
        ):
            virtual = f[f"VTKHDF/CellData/{view}"]
            assert virtual.shape[0] == len(recorded)
            for frame, slot in enumerate(recorded):
                np.testing.assert_array_equal(virtual[frame], f[source][0, 0, slot])
    return len(recorded)


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(steps=step_counts(), cadence=save_cadences())
def test_a_thinned_rollout_is_viewed_over_exactly_its_recorded_slots(
    steps: int, cadence: int
) -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = written_rollout(
            "testing/minimal",
            "case.discretization.spatial.grid=[4,4]",
            tmp_path=Path(directory),
            steps=steps,
            io={**NO_SIDECAR, "save_every_n": cadence},
        )
        with h5py.File(path, "r") as f:
            recorded = np.flatnonzero(np.isfinite(f["time/time_index"][...]))
            np.testing.assert_array_equal(recorded_time_slots(f, sim=0), recorded)

        _sidecar(path, fields=("density", "velocity"))

        assert _assert_view_covers_recorded_slots(path) == len(recorded)


def test_a_cadence_that_leaves_a_gap_before_the_last_frame_is_still_fully_viewed(
    tmp_path: Path,
) -> None:
    """``T=3, k=3`` records steps 1 and 3: the old sidecar stopped at the gap (1
    step)."""
    path = written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[4,4]",
        tmp_path=tmp_path,
        steps=3,
        io={**NO_SIDECAR, "save_every_n": 3},
    )

    _sidecar(path, fields=("density", "velocity"))

    assert _assert_view_covers_recorded_slots(path) == 2


def test_a_time_stride_thins_the_recorded_slots_not_the_raw_axis(
    tmp_path: Path,
) -> None:
    path = written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[4,4]",
        tmp_path=tmp_path,
        steps=9,
        io={**NO_SIDECAR, "save_every_n": 2},
    )

    _sidecar(path, fields=("density", "velocity"), time_stride=2)

    assert _assert_view_covers_recorded_slots(path, stride=2) == 3


def test_a_virtual_view_that_cannot_read_its_source_shows_nan_not_zeros(
    sod_copy: Path,
) -> None:
    """VTK's HDF5 reads a source it cannot decode as the view's fill value."""
    _sidecar(sod_copy)

    with h5py.File(sod_copy, "r") as f:
        density = f["VTKHDF/CellData/density"]
        assert density.is_virtual
        assert np.isnan(density.fillvalue)


def test_a_second_sidecar_replaces_the_first(sod_copy: Path) -> None:
    _sidecar(sod_copy)
    _sidecar(sod_copy, fields=("density",), time_stride=3)

    with h5py.File(sod_copy, "r") as f:
        total = f["observables/density"].shape[2]
        assert f["VTKHDF/CellData/density"].shape == (len(range(0, total, 3)), 8)
        assert f["VTKHDF/CellData/density"].is_virtual
        assert "VTKHDF/CellData/pressure" not in f


# ---- interrupted and unusable rollouts ------------------------------------------------


def test_an_interrupted_rollout_shows_only_the_steps_that_were_written(
    tmp_path: Path,
) -> None:
    path = interrupted_rollout(
        "testing/minimal_weakly",
        "case.discretization.spatial.grid=[4,4]",
        tmp_path=tmp_path,
        stop_at=3,
        steps=8,
        io={**NO_SIDECAR, "use_fill_value": True},
    )

    _sidecar(path, on_interrupt="partial")

    with h5py.File(path, "r") as f:
        assert f["observables/density"].shape[2] == 8
        assert int(f["VTKHDF/Steps"].attrs["NSteps"]) == 3

    assert _assert_view_covers_recorded_slots(path) == 3


def test_a_thinned_interrupted_rollout_is_viewed_over_the_slots_it_recorded(
    tmp_path: Path,
) -> None:
    path = interrupted_rollout(
        "testing/minimal_weakly",
        "case.discretization.spatial.grid=[4,4]",
        tmp_path=tmp_path,
        stop_at=5,
        steps=9,
        io={**NO_SIDECAR, "save_every_n": 2},
    )

    _sidecar(path, fields=("density", "velocity"))

    with h5py.File(path, "r") as f:
        assert np.isnan(f["time/time_index"][...]).any()
    assert _assert_view_covers_recorded_slots(path) >= 2


def test_an_interrupted_rollout_can_be_left_without_a_sidecar(tmp_path: Path) -> None:
    path = interrupted_rollout(
        "testing/minimal_weakly",
        "case.discretization.spatial.grid=[4,4]",
        tmp_path=tmp_path,
        stop_at=3,
        steps=8,
        io=NO_SIDECAR,
    )

    assert _sidecar(path, on_interrupt="skip") is None

    with h5py.File(path, "r") as f:
        assert "VTKHDF" not in f


def test_a_file_without_observables_has_nothing_to_view(tmp_path: Path) -> None:
    """A file with a discretization and no observables is the honest 'empty' input."""
    path = tmp_path / "empty.h5"
    with h5py.File(path, "w") as f:
        f.attrs["discretization"] = (
            '{"spatial":{"type":"provided","grid":[4],"length":[1.0],'
            '"resolution":0.25,"unit":"-"},"temporal":{"type":"provided","grid":2,'
            '"length":0.1,"resolution":0.05,"unit":"-"}}'
        )

    with pytest.raises(ValueError, match="no time series and no observables"):
        _sidecar(path)


@pytest.mark.parametrize("mode", ["partial", "skip"])
def test_the_interrupt_modes_are_partial_and_skip(mode: str) -> None:
    config = vtkhdf_sidecar_config_from_io(
        IOConfig(viz={"vtkhdf_sidecar": True, "vtkhdf_sidecar_on_interrupt": mode})
    )

    assert config is not None
    assert config.on_interrupt == mode


def test_an_interrupt_mode_that_means_nothing_is_refused() -> None:
    with pytest.raises(ValueError, match="'partial' or 'skip'"):
        vtkhdf_sidecar_config_from_io(
            IOConfig(
                viz={
                    "vtkhdf_sidecar": True,
                    "vtkhdf_sidecar_on_interrupt": "overwrite",
                }
            )
        )
