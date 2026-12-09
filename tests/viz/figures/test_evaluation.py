# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Reference states and styles of the evaluation plots: `neurde.viz.figures.evaluation.py`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from neurde.config.components.plots import FigureOutputConfig
from neurde.io.rollout.forecast_arrays import forecast_series
from neurde.viz.figures.backends.base import Backend, get_backend
from neurde.viz.figures.build.comparison import ComparisonOptions
from neurde.viz.figures.evaluation import (
    apply_plot_offset,
    get_plot_style,
    get_reference_plot_state,
    plot_evaluation_result,
    plot_forecast,
)
from tests.support.assertions import present
from tests.support.externals import plotly_with_a_recorded_kaleido
from tests.support.lbm import lbm_solver
from tests.support.solvers import solver_for


def test_get_reference_plot_state_uses_generic_sound_speed_fallback() -> None:
    solver = lbm_solver(solver_for("testing/minimal_weakly"))

    reference_state = get_reference_plot_state(solver)

    assert reference_state["density"] == pytest.approx(1.0)
    assert reference_state["fluid_sound_speed"] == pytest.approx(3.0**-0.5)


def test_get_plot_style_pressure_uses_reference_state() -> None:
    solver = lbm_solver(solver_for("testing/minimal_weakly"))

    style = get_plot_style("pressure", solver)

    assert style.label == "pressure'"
    assert style.symmetric is True
    assert style.offset == pytest.approx(1.0 / 3.0)


def test_a_solver_host_is_styled_as_its_solver() -> None:
    """The eval app hands the figures the host it evaluated, not the solver."""
    solver = solver_for("testing/minimal_weakly")

    assert get_reference_plot_state(solver) == get_reference_plot_state(
        lbm_solver(solver)
    )
    assert get_plot_style("Feq", solver).label == "Feq'"
    np.testing.assert_allclose(
        present(get_plot_style("Feq", solver).offset),
        present(get_plot_style("Feq", lbm_solver(solver)).offset),
    )


@pytest.mark.parametrize(
    ("variable", "label"),
    [
        pytest.param("Feq", "Feq'", id="Feq"),
        pytest.param("Geq", "Geq'", id="Geq"),
        pytest.param("F", "Feq'", id="F-shown-as-its-equilibrium"),
        pytest.param("G", "Geq'", id="G-shown-as-its-equilibrium"),
    ],
)
def test_population_plots_are_offset_by_the_reference_equilibrium(
    variable: str, label: str
) -> None:
    solver = lbm_solver(solver_for("testing/minimal_compressible"))

    style = get_plot_style(variable, solver)

    density = float(solver.physics.physics_parameters.reference.density)
    np.testing.assert_allclose(
        present(style.offset),
        (solver.lattice.static_weights.squeeze() * density).numpy(),
    )
    assert style.label == label
    assert style.symmetric is True


def test_the_stability_scale_is_plotted_unshifted_and_one_signed() -> None:
    style = get_plot_style("stability_scale", lbm_solver(solver_for("testing/minimal")))

    assert style.label == "α"
    assert style.offset is None
    assert style.symmetric is False


@pytest.mark.parametrize(
    ("variable", "symmetric"),
    [
        pytest.param("velocity", True, id="velocity"),
        pytest.param("momentum_density", True, id="momentum_density"),
        pytest.param("magnetic_field", True, id="magnetic_field"),
        pytest.param("temperature", False, id="temperature"),
        pytest.param("a_variable_nobody_named", None, id="unknown"),
    ],
)
def test_a_plot_style_says_whether_the_quantity_is_signed_positive_or_unknown(
    variable: str, symmetric: bool | None
) -> None:
    solver = lbm_solver(solver_for("testing/minimal"))

    assert get_plot_style(variable, solver).symmetric is symmetric


def test_apply_plot_offset_broadcasts_per_channel_offsets():
    data = np.arange(8, dtype=np.float32).reshape(2, 2, 2)

    shifted = apply_plot_offset(data, np.array([1.0, 10.0], dtype=np.float32))

    np.testing.assert_allclose(
        shifted,
        np.array(
            [[[-1.0, 0.0], [1.0, 2.0]], [[-6.0, -5.0], [-4.0, -3.0]]],
            dtype=np.float32,
        ),
    )


# ---- the figures a forecast draws ---------------------------------------------------------


def _draw_forecast(
    tmp_path: Path,
    pred: dict[str, torch.Tensor],
    targets: dict[int, dict],
    *,
    plot_pred_lengths: list[int] | None = None,
    heatmap: bool = False,
    line_outs: list[dict[str, int]] | None = None,
    backend: Backend | None = None,
) -> None:
    """`plot_forecast` of *pred* recorded at horizons 1 and 10 against *targets*; it
    draws only the horizons of *plot_pred_lengths* (none by default), through *backend*
    (matplotlib by default)."""
    plot_dir = tmp_path / "plots"
    plot_dir.mkdir(exist_ok=True)
    plot_forecast(
        forecast_series(pred, targets, [1, 10]),
        record_steps=[1, 10],
        plot_steps=plot_pred_lengths or [],
        plot_dir=plot_dir,
        start_idx=0,
        model=lbm_solver(solver_for("testing/minimal")),
        backend=backend or get_backend("matplotlib"),
        options=ComparisonOptions(),
        heatmap=heatmap,
        line_outs=line_outs,
    )


PRED = {
    "density": torch.zeros(1, 1, 2, 4, 4),
    "velocity": torch.zeros(1, 2, 2, 4, 4),
}
"""Predictions at two horizons, laid out ``(B, C, n_steps, *spatial)``."""


def test_a_forecast_draws_one_figure_per_variable_and_plotted_horizon(
    tmp_path: Path,
) -> None:
    targets = {
        1: {
            "density": torch.ones(1, 1, 1, 4, 4),
            "velocity": torch.zeros(1, 2, 1, 4, 4),
        }
    }

    _draw_forecast(tmp_path, PRED, targets, plot_pred_lengths=[1])

    assert sorted(p.name for p in (tmp_path / "plots").iterdir()) == [
        "forecast_density_t0-0_dt-1.png",
        "forecast_velocity_t0-0_dt-1.png",
    ]


def test_a_forecast_draws_heatmaps_and_line_outs_into_their_own_directories(
    tmp_path: Path,
) -> None:
    targets = {1: {"density": torch.ones(1, 1, 1, 4, 4)}}

    _draw_forecast(
        tmp_path,
        PRED,
        targets,
        plot_pred_lengths=[1],
        heatmap=True,
        line_outs=[{"axis": 1, "index": 2}],
    )

    plots = tmp_path / "plots"
    assert (plots / "heatmap" / "forecast_density_t0-0_dt-1.png").is_file()
    assert (plots / "line_ax1_i2" / "forecast_density_t0-0_dt-1.png").is_file()


def test_an_open_loop_horizon_is_drawn_as_a_lone_prediction(tmp_path: Path) -> None:
    _draw_forecast(tmp_path, PRED, {}, plot_pred_lengths=[10])

    assert (tmp_path / "plots" / "forecast_density_t0-0_dt-10.png").is_file()


def test_a_plot_step_that_was_not_recorded_is_refused_with_the_list(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match=r"plot_steps \[3, 7\] were not recorded"):
        _draw_forecast(tmp_path, PRED, {}, plot_pred_lengths=[1, 3, 7])

    assert not list((tmp_path / "plots").iterdir())


def test_the_output_format_of_the_backend_is_the_suffix_of_every_forecast_figure(
    tmp_path: Path,
) -> None:
    targets = {1: {"density": torch.ones(1, 1, 1, 4, 4)}}

    _draw_forecast(
        tmp_path,
        PRED,
        targets,
        plot_pred_lengths=[1],
        heatmap=True,
        line_outs=[{"axis": 1, "index": 2}],
        backend=get_backend("matplotlib", FigureOutputConfig(format="svg")),
    )

    plots = tmp_path / "plots"
    assert (plots / "heatmap" / "forecast_density_t0-0_dt-1.svg").is_file()
    assert (plots / "line_ax1_i2" / "forecast_density_t0-0_dt-1.svg").is_file()
    assert list(plots.glob("*/*.png")) == []


def test_a_forecast_draws_all_its_plotly_figures_with_one_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = plotly_with_a_recorded_kaleido(monkeypatch)
    targets = {
        1: {
            "density": torch.ones(1, 1, 1, 4, 4),
            "velocity": torch.zeros(1, 2, 1, 4, 4),
        }
    }

    _draw_forecast(
        tmp_path,
        PRED,
        targets,
        plot_pred_lengths=[1],
        heatmap=True,
        line_outs=[{"axis": 1, "index": 2}],
        backend=get_backend("plotly"),
    )

    assert [event for event, _ in calls.events] == [
        "start",
        *["image"] * 4,
        "stop",
    ]


def test_an_evaluation_figure_is_named_after_the_output_format(tmp_path: Path) -> None:
    data = np.random.default_rng(0).standard_normal((1, 4, 4))

    plot_evaluation_result(
        pred_data=data,
        target_data=data,
        label="density",
        model=lbm_solver(solver_for("testing/minimal")),
        backend=get_backend("matplotlib", FigureOutputConfig(format="jpg")),
        plot_dir=tmp_path,
        filename="eval_density_0",
        options=ComparisonOptions(),
    )

    assert [p.name for p in tmp_path.iterdir()] == ["eval_density_0.jpg"]
