# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/diagnostics/periodic/run.py`: the periodic-flow analysis of a rollout file.

The rollout is what a real simulation writes (`tests/diagnostics/conftest.py`), so the
metadata the analysis needs (lattice, reference sound speed, grid spacing) is the
metadata a simulation stamps.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from neurde.config.components.plots import FigureOutputConfig, PlotsConfig
from neurde.config.task_models import AnalyzePeriodicFlowTaskConfig
from neurde.diagnostics.periodic.numerics import kinetic_energy
from neurde.diagnostics.periodic.run import run_periodic_flow_analysis
from neurde.io.rollout.read.grouped import GroupedRolloutReader
from tests.support.externals import plotly_with_a_recorded_kaleido
from tests.support.rollout_files import written_rollout

PLOTS = PlotsConfig()


def _task(rollout: Path, out_dir: Path, **fields: Any) -> AnalyzePeriodicFlowTaskConfig:
    return AnalyzePeriodicFlowTaskConfig(
        input_file=str(rollout), output_dir=str(out_dir), make_plots=False, **fields
    )


def test_a_default_analysis_writes_statistics_spectra_and_metadata(
    periodic_rollout: Path, tmp_path: Path
) -> None:
    outputs = run_periodic_flow_analysis(
        _task(periodic_rollout, tmp_path / "out", spectrum_steps=[0, 2]),
        plots=PLOTS,
        print_outputs=False,
    )

    assert outputs["statistics_csv"].is_file()
    assert outputs["spectra_npz"].is_file()
    assert outputs["metadata_json"].is_file()
    assert "statistics_figure" not in outputs
    assert "structure_functions_npz" not in outputs
    assert "two_point_correlations_npz" not in outputs


def test_the_statistics_hold_the_kinetic_energy_of_each_saved_frame(
    periodic_rollout: Path, tmp_path: Path
) -> None:
    outputs = run_periodic_flow_analysis(
        _task(periodic_rollout, tmp_path / "out"), plots=PLOTS, print_outputs=False
    )

    series = np.load(outputs["statistics_npz"])
    with GroupedRolloutReader.open(periodic_rollout) as reader:
        expected = [
            kinetic_energy(
                np.stack(
                    [reader.read_slab("velocity", step, channel=c) for c in (0, 1)]
                )
            )
            for step in range(3)
        ]
    np.testing.assert_array_equal(series["step"], [0, 1, 2])
    np.testing.assert_allclose(series["kinetic_energy"], expected, rtol=1e-12)


def test_the_spectra_are_stored_for_the_requested_steps_only(
    periodic_rollout: Path, tmp_path: Path
) -> None:
    outputs = run_periodic_flow_analysis(
        _task(periodic_rollout, tmp_path / "out", spectrum_steps=[0, 2]),
        plots=PLOTS,
        print_outputs=False,
    )

    assert sorted(np.load(outputs["spectra_npz"]).files) == ["E_0", "E_2", "k_0", "k_2"]


def test_requested_structure_and_correlation_steps_add_their_outputs(
    periodic_rollout: Path, tmp_path: Path
) -> None:
    outputs = run_periodic_flow_analysis(
        _task(
            periodic_rollout,
            tmp_path / "out",
            structure_steps=[1],
            correlation_steps=[1],
        ),
        plots=PLOTS,
        print_outputs=False,
    )

    assert outputs["structure_functions_npz"].is_file()
    assert outputs["two_point_correlations_npz"].is_file()


def test_figures_are_written_when_asked_for(
    periodic_rollout: Path, tmp_path: Path
) -> None:
    task = AnalyzePeriodicFlowTaskConfig(
        input_file=str(periodic_rollout),
        output_dir=str(tmp_path / "out"),
        make_plots=True,
        spectrum_steps=[0],
    )

    outputs = run_periodic_flow_analysis(task, plots=PLOTS, print_outputs=False)

    figures = [path for path in outputs.values() if path.suffix == ".png"]
    assert outputs["statistics_figure"] in figures
    assert outputs["spectrum_figure"] in figures
    assert all(path.stat().st_size > 0 for path in figures)
    assert all(path.is_file() for path in outputs.values())


def test_the_metadata_records_the_task_that_was_run(
    periodic_rollout: Path, tmp_path: Path
) -> None:
    outputs = run_periodic_flow_analysis(
        _task(periodic_rollout, tmp_path / "out", spectrum_steps=[0, 2]),
        plots=PLOTS,
        print_outputs=False,
    )

    metadata = json.loads(outputs["metadata_json"].read_text())
    assert metadata["input_file"] == str(periodic_rollout)
    assert metadata["spectrum_steps"] == [0, 2]
    assert metadata["make_plots"] is False


def test_a_rollout_that_does_not_exist_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing.h5"):
        run_periodic_flow_analysis(
            _task(tmp_path / "missing.h5", tmp_path / "out"),
            plots=PLOTS,
            print_outputs=False,
        )


def test_a_flow_at_rest_is_plotted_without_error(tmp_path: Path) -> None:
    rollout = written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[8,8]",
        tmp_path=tmp_path,
        steps=2,
    )
    task = AnalyzePeriodicFlowTaskConfig(
        input_file=str(rollout), output_dir=str(tmp_path / "out"), make_plots=True
    )

    outputs = run_periodic_flow_analysis(task, plots=PLOTS, print_outputs=False)

    figures = [path for path in outputs.values() if path.suffix == ".png"]
    assert outputs["statistics_figure"] in figures
    assert all(path.stat().st_size > 0 for path in figures)
    assert all(path.is_file() for path in outputs.values())


def test_the_plots_config_sets_the_format_of_every_figure(
    periodic_rollout: Path, tmp_path: Path
) -> None:
    task = AnalyzePeriodicFlowTaskConfig(
        input_file=str(periodic_rollout),
        output_dir=str(tmp_path / "out"),
        make_plots=True,
        spectrum_steps=[0],
        correlation_steps=[1],
        structure_steps=[1],
    )
    plots = PlotsConfig(output=FigureOutputConfig(format="svg"))

    outputs = run_periodic_flow_analysis(task, plots=plots, print_outputs=False)

    figures = {name: path for name, path in outputs.items() if name.endswith("_figure")}
    assert {
        "statistics_figure",
        "spectrum_figure",
        "two_point_correlations_figure",
        "structure_functions_figure",
    } <= set(figures)
    assert {path.suffix for path in figures.values()} == {".svg"}
    assert not any(path.suffix == ".png" for path in outputs.values())


def test_the_plotly_backend_draws_the_figures_through_its_browser_session(
    periodic_rollout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = plotly_with_a_recorded_kaleido(monkeypatch)
    task = AnalyzePeriodicFlowTaskConfig(
        input_file=str(periodic_rollout),
        output_dir=str(tmp_path / "out"),
        make_plots=True,
        spectrum_steps=[0],
    )
    plots = PlotsConfig.model_validate({"backend": "plotly"})

    outputs = run_periodic_flow_analysis(task, plots=plots, print_outputs=False)

    figures = [path for name, path in outputs.items() if name.endswith("_figure")]
    assert len(calls.named("image")) == len(figures) >= 3
    assert len(calls.named("start")) == len(calls.named("stop")) == 1
