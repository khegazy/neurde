# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/diagnostics/periodic/writers.py`: what the analysis leaves on disk."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from neurde.config.components.plots import FigureOutputConfig
from neurde.diagnostics.periodic.analyze import analyze_rollout
from neurde.diagnostics.periodic.writers import (
    write_outputs,
    write_statistics_csv,
    write_structure_outputs,
)
from neurde.viz.figures.backends.base import get_backend


def test_the_statistics_csv_has_the_step_column_first_then_the_rest_sorted(
    tmp_path: Path,
) -> None:
    series = {
        "step": np.array([0, 1, 2]),
        "kinetic_energy": np.array([3.0, 2.0, 1.0]),
        "enstrophy": np.array([0.5, 0.25, 0.125]),
    }
    path = tmp_path / "nested" / "stats.csv"

    write_statistics_csv(path, series)

    with path.open() as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["step", "enstrophy", "kinetic_energy"]
    assert [float(v) for v in rows[3]] == [2.0, 0.125, 1.0]
    assert len(rows) == 4


def test_the_outputs_read_back_as_the_analysis_computed_them(
    periodic_rollout: Path, tmp_path: Path
) -> None:
    series, spectra = analyze_rollout(periodic_rollout, spectrum_steps=[0, 2])

    outputs = write_outputs(
        tmp_path,
        series,
        spectra,
    )

    stored = np.load(outputs["statistics_npz"])
    assert sorted(stored.files) == sorted(series)
    for key, values in series.items():
        np.testing.assert_array_equal(stored[key], values)
    shells, energy = spectra[2]
    spectrum = np.load(outputs["spectra_npz"])
    np.testing.assert_array_equal(spectrum["k_2"], shells)
    np.testing.assert_array_equal(spectrum["E_2"], energy)


def test_the_output_prefix_names_every_file(
    periodic_rollout: Path, tmp_path: Path
) -> None:
    series, spectra = analyze_rollout(periodic_rollout)

    outputs = write_outputs(
        tmp_path,
        series,
        spectra,
        output_prefix="tgv",
    )

    assert {path.name for path in outputs.values()} == {
        "tgv_statistics.csv",
        "tgv_statistics.npz",
        "tgv_energy_spectra.npz",
    }


def test_a_backend_draws_the_statistics_and_the_spectrum_in_its_file_format(
    periodic_rollout: Path, tmp_path: Path
) -> None:
    series, spectra = analyze_rollout(periodic_rollout, spectrum_steps=[0, 2])
    backend = get_backend("matplotlib", FigureOutputConfig(format="svg"))

    outputs = write_outputs(
        tmp_path, series, spectra, backend=backend, output_prefix="tgv"
    )

    assert outputs["statistics_figure"] == tmp_path / "tgv_statistics.svg"
    assert outputs["spectrum_figure"] == tmp_path / "tgv_energy_spectrum.svg"
    assert all(path.stat().st_size > 0 for path in outputs.values())


def test_an_empty_structure_set_writes_no_file(tmp_path: Path) -> None:
    outputs = write_structure_outputs(tmp_path / "out", {})

    assert outputs == {}
    assert not (tmp_path / "out").exists()


def test_the_structure_functions_read_back_as_the_analysis_computed_them(
    tmp_path: Path,
) -> None:
    structures = {4: {"S2": np.array([1.0, 2.0])}, 8: {"S2": np.array([3.0, 5.0])}}

    outputs = write_structure_outputs(tmp_path, structures)

    stored = np.load(outputs["structure_functions_npz"])
    assert sorted(stored.files) == ["S2_4", "S2_8"]
    np.testing.assert_array_equal(stored["S2_8"], [3.0, 5.0])
