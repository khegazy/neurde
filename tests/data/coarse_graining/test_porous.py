# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Coarse-graining a porous medium (`neurde/data/coarse_graining/ops/porous.py`): the fields
are averaged over the fluid of a coarse cell, the porosity is written, and the fine
geometry is left behind.

The fine file is a real rollout of the periodic ``testing/minimal`` box whose fields are
overwritten with a medium of known solution: the left quarter of the box is solid, and the
column beside it is half a cell of fluid.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from neurde.data.coarse_graining.config import CoarseGrainConfig
from neurde.data.coarse_graining.pipeline import coarse_grain_data
from tests.support.rollout_files import written_rollout

GRID = 16
FRAMES = 8
SOLID_COLUMNS = 4
"""Columns 0-3 are solid, column 4 is half fluid, the rest open."""
PRESSURE = 3.0
SPEED = 2.0


def fluid_fraction() -> np.ndarray:
    phi = np.ones((GRID, GRID))
    phi[:SOLID_COLUMNS] = 0.0
    phi[SOLID_COLUMNS] = 0.5
    return phi


def make_porous(source: Path, path: Path) -> Path:
    """Copy *source* to *path* with its density and velocity ``PRESSURE`` and ``SPEED``
    in the fluid and 0 in the solid, and the fluid fraction recorded as ``obstacles/``;
    a slot the source did not record stays unrecorded (NaN) in all of them."""
    shutil.copy(source, path)
    phi = fluid_fraction()
    with h5py.File(path, "r+") as f:
        recorded = np.isfinite(f["time/time_index"][()])
        for root, frames in (("", FRAMES), ("initial_conditions/", 1)):
            slots = recorded if root == "" else np.ones(1, dtype=bool)
            for name, value in (("density", PRESSURE), ("velocity", SPEED)):
                field = f[f"{root}observables/{name}"]
                values = field[()]
                values[:, :, slots] = value * (phi > 0)
                field[...] = values
            fraction = np.repeat(phi[:, :, None], frames, axis=2)
            fraction[:, :, ~slots] = np.nan
            f.create_dataset(f"{root}obstacles/fluid_fraction", data=fraction)
            f.create_dataset(f"{root}obstacles/fluid_mask", data=fraction > 0.0)
    return path


@pytest.fixture(scope="module")
def porous_rollout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    source = written_rollout(
        "testing/minimal",
        f"case.discretization.spatial.grid=[{GRID},{GRID}]",
        tmp_path=tmp_path_factory.mktemp("source"),
        steps=FRAMES,
    )
    return make_porous(source, tmp_path_factory.mktemp("porous") / "rollout.h5")


@pytest.fixture(scope="module")
def thinned_porous_rollout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Every third step recorded."""
    source = written_rollout(
        "testing/minimal",
        f"case.discretization.spatial.grid=[{GRID},{GRID}]",
        tmp_path=tmp_path_factory.mktemp("thin_source"),
        steps=FRAMES,
        io={"save_every_n": 3},
    )
    return make_porous(source, tmp_path_factory.mktemp("thin_porous") / "rollout.h5")


def coarse(rollout: Path, tmp_path: Path, **changes: Any) -> CoarseGrainConfig:
    """Halve the grid, keep every frame, box filter, no vorticity."""
    settings: dict[str, Any] = {
        "input_file": rollout,
        "output_dir": tmp_path / "out",
        "tier_layout": "flat",
        "targets_spatial": [GRID // 2, GRID // 2],
        "temporal_factor": 1,
        "scheduler": "sync",
        "filter": "box",
        "vorticity": "none",
        "io": {"backend": "hdf5", "compression": None, "async_writer": False},
    }
    return CoarseGrainConfig(**{**settings, **changes})


def cell_porosity() -> np.ndarray:
    """The ``(8, 8)`` mean of the fluid fraction over 2 x 2 cells."""
    return fluid_fraction().reshape(8, 2, 8, 2).mean(axis=(1, 3))


def test_the_porosity_is_the_mean_of_the_fluid_fraction_of_each_cell(
    porous_rollout: Path, tmp_path: Path
) -> None:
    config = coarse(porous_rollout, tmp_path)

    coarse_grain_data(config)

    with h5py.File(config.output_file_path) as f:
        porosity = f["observables/porosity"][()]
        initial = f["initial_conditions/observables/porosity"][()]
    assert porosity.shape == (1, 1, FRAMES, 8, 8)
    np.testing.assert_allclose(porosity[0, 0, 3], cell_porosity(), rtol=1e-12)
    np.testing.assert_allclose(initial[0, 0, 0], cell_porosity(), rtol=1e-12)
    assert porosity[0, 0, 3, 0, 0] == 0.0
    assert porosity[0, 0, 3, 2, 0] == 0.75
    assert porosity[0, 0, 3, 7, 7] == 1.0


def test_a_state_is_the_mean_over_the_fluid_not_over_the_cell(
    porous_rollout: Path, tmp_path: Path
) -> None:
    """The stored density is 0 in the solid: the plain mean of a cell that is half solid
    reads half the fluid's value, the intrinsic mean the fluid's own; a cell that is all
    solid has no fluid and reads 0."""
    config = coarse(porous_rollout, tmp_path)

    coarse_grain_data(config)

    with h5py.File(config.output_file_path) as f:
        density = f["observables/density"][0, 0, 3]
        initial = f["initial_conditions/observables/density"][0, 0, 0]
    expected = np.where(cell_porosity() > 0, PRESSURE, 0.0)
    np.testing.assert_allclose(density, expected, rtol=1e-12)
    np.testing.assert_allclose(initial, expected, rtol=1e-12)


def test_the_velocity_is_the_flux_through_the_cell(
    porous_rollout: Path, tmp_path: Path
) -> None:
    """The superficial velocity, porosity times the speed of the fluid; naming it in
    ``superficial`` is what makes it so, and emptying that list makes it intrinsic."""
    config = coarse(porous_rollout, tmp_path)
    intrinsic = coarse(porous_rollout, tmp_path / "intrinsic", superficial=[])

    coarse_grain_data(config)
    coarse_grain_data(intrinsic)

    with (
        h5py.File(config.output_file_path) as flux,
        h5py.File(intrinsic.output_file_path) as state,
    ):
        np.testing.assert_allclose(
            flux["observables/velocity"][0, 0, 3], SPEED * cell_porosity(), rtol=1e-12
        )
        np.testing.assert_allclose(
            state["observables/velocity"][0, 0, 3],
            np.where(cell_porosity() > 0, SPEED, 0.0),
            rtol=1e-12,
        )


def test_a_time_reduction_averages_over_the_fluid_of_its_window(
    porous_rollout: Path, tmp_path: Path
) -> None:
    config = coarse(porous_rollout, tmp_path, temporal_factor=2, time_method="mean")

    coarse_grain_data(config)

    with h5py.File(config.output_file_path) as f:
        assert f["observables/density"].shape == (1, 1, FRAMES // 2, 8, 8)
        np.testing.assert_allclose(
            f["observables/density"][0, 0, 1],
            np.where(cell_porosity() > 0, PRESSURE, 0.0),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            f["observables/porosity"][0, 0, 1], cell_porosity(), rtol=1e-12
        )


def test_a_slot_the_rollout_did_not_record_stays_unrecorded(
    thinned_porous_rollout: Path, tmp_path: Path
) -> None:
    """Not an empty cell: a NaN fraction is no fluid information, and reads NaN."""
    config = coarse(thinned_porous_rollout, tmp_path)

    coarse_grain_data(config)

    with (
        h5py.File(thinned_porous_rollout) as fine,
        h5py.File(config.output_file_path) as out,
    ):
        recorded = np.isfinite(fine["time/time_index"][()])
        assert not recorded.all()
        for name in ("density", "velocity", "porosity"):
            field = out[f"observables/{name}"][()]
            assert np.isnan(field[:, :, ~recorded]).all(), name
            assert np.isfinite(field[:, :, recorded]).all(), name
        np.testing.assert_allclose(
            out["observables/density"][0, 0, np.flatnonzero(recorded)[0]],
            np.where(cell_porosity() > 0, PRESSURE, 0.0),
            rtol=1e-12,
        )


def test_the_fine_geometry_is_not_carried_to_the_coarse_file(
    porous_rollout: Path, tmp_path: Path
) -> None:
    """Its shape is the fine grid's, and the porosity replaces it."""
    config = coarse(porous_rollout, tmp_path)

    coarse_grain_data(config)

    with h5py.File(config.output_file_path) as f:
        assert "obstacles" not in f
        assert "geometry" not in f
        assert "obstacles" not in f["initial_conditions"]


def test_without_a_fluid_fraction_the_mean_is_plain_and_no_porosity_is_written(
    porous_rollout: Path, tmp_path: Path
) -> None:
    config = coarse(porous_rollout, tmp_path, fluid_fraction=None)

    coarse_grain_data(config)

    with h5py.File(config.output_file_path) as f:
        assert "observables/porosity" not in f
        density = f["observables/density"][0, 0, 3]
    open_cells = (fluid_fraction() > 0).reshape(8, 2, 8, 2).mean(axis=(1, 3))
    np.testing.assert_allclose(density, PRESSURE * open_cells, rtol=1e-12)


def test_a_fourier_cutoff_does_not_average_over_the_fluid(
    porous_rollout: Path, tmp_path: Path
) -> None:
    config = coarse(porous_rollout, tmp_path, filter="spectral_cutoff")

    with pytest.raises(ValueError, match="fluid of a cell"):
        coarse_grain_data(config)


def test_the_adios2_backend_refuses_what_it_does_not_average_over_the_fluid_of(
    porous_rollout: Path, tmp_path: Path
) -> None:
    config = coarse(
        porous_rollout,
        tmp_path,
        io={"backend": "adios2", "compression": None, "async_writer": False},
    )

    with pytest.raises(ValueError, match="hdf5 backend"):
        coarse_grain_data(config)
