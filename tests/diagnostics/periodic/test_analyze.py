# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/diagnostics/periodic/analyze.py`: statistics and spectra read off a
rollout."""

from __future__ import annotations

import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest
from neurde.diagnostics.periodic.analyze import (
    analyze_rollout,
    analyze_rollout_inertial_spectra,
)
from neurde.io.rollout.write import write_grouped_rollout_file
from tests.support.contexts import grid_config
from tests.support.rollout_files import rollout_copy


def test_sampling_every_other_frame_still_ends_on_the_last(
    periodic_rollout: Path,
) -> None:
    series, _ = analyze_rollout(periodic_rollout, sample_every=2)

    assert series["step"].tolist() == [0, 2]


def test_sampling_every_frame_keeps_them_all(periodic_rollout: Path) -> None:
    series, spectra = analyze_rollout(periodic_rollout, spectrum_steps=[1])

    assert series["step"].tolist() == [0, 1, 2]
    assert list(spectra) == [1]


def test_a_spectrum_step_outside_the_rollout_is_refused(
    periodic_rollout: Path,
) -> None:
    with pytest.raises(ValueError, match="not a recorded slot"):
        analyze_rollout(periodic_rollout, spectrum_steps=[7])


def test_a_thinned_rollout_is_sampled_at_its_recorded_slots(
    thinned_periodic_rollout: Path,
) -> None:
    with h5py.File(thinned_periodic_rollout) as handle:
        recorded = np.flatnonzero(np.isfinite(handle["time/time_index"][:]))
    assert 0 < recorded.size < 9

    series, spectra = analyze_rollout(thinned_periodic_rollout)
    every_other, _ = analyze_rollout(thinned_periodic_rollout, sample_every=2)

    assert series["step"].tolist() == recorded.tolist()
    assert np.isfinite(series["kinetic_energy"]).all()
    assert np.isfinite(series["d_kinetic_energy_dt"]).all()
    assert every_other["step"].tolist() == [
        *recorded[::2].tolist(),
        *([int(recorded[-1])] if recorded.size % 2 == 0 else []),
    ]
    assert set(spectra) == {int(recorded[0]), int(recorded[-1])}


def test_a_spectrum_of_an_unrecorded_slot_is_refused(
    thinned_periodic_rollout: Path,
) -> None:
    with h5py.File(thinned_periodic_rollout) as handle:
        blank = int(np.flatnonzero(np.isnan(handle["time/time_index"][:]))[0])

    with pytest.raises(ValueError, match="not a recorded slot"):
        analyze_rollout(thinned_periodic_rollout, spectrum_steps=[blank])


def test_a_non_positive_sampling_stride_is_refused(periodic_rollout: Path) -> None:
    with pytest.raises(ValueError, match="positive"):
        analyze_rollout(periodic_rollout, sample_every=0)


def test_the_spacing_given_overrides_the_files_resolution(
    periodic_rollout: Path,
) -> None:
    unit, _ = analyze_rollout(periodic_rollout, spacing=1.0)
    doubled, _ = analyze_rollout(periodic_rollout, spacing=2.0)

    # Velocity gradients scale with 1 / dx; the kinetic energy does not.
    assert doubled["kinetic_energy"].tolist() == unit["kinetic_energy"].tolist()
    assert doubled["enstrophy"][1] == pytest.approx(unit["enstrophy"][1] / 4.0)


def test_a_spectrum_step_carries_its_shells_and_a_positive_energy(
    periodic_rollout: Path,
) -> None:
    series, spectra = analyze_rollout(periodic_rollout, spectrum_steps=[0, 2])

    assert np.isfinite(series["kinetic_energy"]).all()
    assert set(spectra) == {0, 2}
    shells, energy = spectra[0]
    assert shells.ndim == 1
    assert energy.shape == shells.shape
    assert float(np.sum(energy)) > 0.0


def test_a_rollout_without_a_velocity_is_refused(
    periodic_rollout: Path, tmp_path: Path
) -> None:
    broken = rollout_copy(periodic_rollout, tmp_path / "rollout.h5")
    with h5py.File(broken, "r+") as handle:
        del handle["observables/velocity"]

    with pytest.raises(KeyError, match="velocity"):
        analyze_rollout(broken)


def _three_dimensional_rollout(path: Path, *, magnetic: bool) -> Path:
    shape = (8, 8, 8)
    rng = np.random.default_rng(0)
    observables = {"velocity": rng.normal(size=(1, 3, 2, *shape))}
    if magnetic:
        observables["magnetic_field"] = rng.normal(size=(1, 3, 2, *shape))
    return write_grouped_rollout_file(
        path / "rollout.h5",
        backend="hdf5",
        discretization=grid_config(shape),
        observables=observables,
        dists={},
        time=np.arange(2, dtype=np.float64),
        time_index=np.arange(2, dtype=np.int64),
    )


@pytest.mark.parametrize(
    ("magnetic", "family"),
    [(False, "three_dimensional_energy"), (True, "mhd_energy")],
)
def test_an_enstrophy_rate_that_the_family_ignores_is_warned_about(
    tmp_path: Path, magnetic: bool, family: str
) -> None:
    rollout = _three_dimensional_rollout(tmp_path, magnetic=magnetic)

    with pytest.warns(UserWarning, match=f"ignored.*{family}"):
        name, _ = analyze_rollout_inertial_spectra(rollout, enstrophy_transfer_rate=0.1)

    assert name == family


def test_the_two_dimensional_family_uses_the_enstrophy_rate_without_a_warning(
    periodic_rollout: Path,
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        name, spectra = analyze_rollout_inertial_spectra(
            periodic_rollout, enstrophy_transfer_rate=0.1
        )

    assert name == "two_dimensional_cascade"
    assert "direct_enstrophy_cascade_compensated" in spectra[0]
