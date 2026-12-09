# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Training-time snapshots: `neurde.viz.figures.training.py`.

A snapshot is one validation sample pushed through the model being trained, so each row
builds a real one-epoch trainer (a learned equilibrium or a stabilizer) over a real
rollout and hands `log_training_snapshots` the model and validation dataset the trainer
itself holds. Figures are matplotlib (the default backend): no browser is involved, and
the experiment tracker is the recording fake. The correlation figures follow the
backend and the ``save_disk`` / ``log_tracker`` rule of the snapshots.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from matplotlib.figure import Figure
from neurde.config.components.plots import (
    FigureOutputConfig,
    PlotCorrelationMatrixConfig,
    PlotTrainingConfig,
)
from neurde.logging.experiment import LoggerClass
from neurde.viz.figures.backends.base import BackendName, get_backend
from neurde.viz.figures.evaluation import get_plot_style
from neurde.viz.figures.training import (
    channel_spatial_fields_for_correlation,
    default_training_viz_variables,
    extract_plot_arrays,
    field_pairs,
    log_training_correlation_matrices,
    log_training_snapshots,
    resolve_channel_direction_labels,
    resolve_correlation_matrix_config,
    resolve_visualization_step_every_n,
    resolve_visualization_variables,
)
from tests.support.assertions import narrow
from tests.support.externals import (
    plotly_with_a_recorded_kaleido,
    recording_tracker,
    saved_figures,
)
from tests.support.lbm import lbm_solver
from tests.support.solvers import solver_for
from tests.support.training import trainer_for


def test_visualization_variables_default_to_the_targets_unless_listed() -> None:
    assert resolve_visualization_variables(
        PlotTrainingConfig(), default_variables=["Feq"]
    ) == ["Feq"]
    assert resolve_visualization_variables(
        PlotTrainingConfig(variables=["Geq"]), default_variables=["Feq"]
    ) == ["Geq"]


@pytest.mark.parametrize(
    "config", [None, PlotTrainingConfig(enabled=False)], ids=["absent", "off"]
)
def test_disabled_visualization_has_no_variables(
    config: PlotTrainingConfig | None,
) -> None:
    assert resolve_visualization_variables(config, default_variables=["Feq"]) == []


def test_default_variables_are_the_targets_of_the_train_dataset(
    tmp_path: Path,
) -> None:
    learned_closure, _ = trainer_for(
        "testing/minimal", tmp_path=tmp_path / "learned_closure"
    )
    stabilizer, _ = trainer_for(
        "testing/minimal_stabilizer",
        task="train_collision",
        tmp_path=tmp_path / "stabilizer",
    )

    assert default_training_viz_variables(
        learned_closure.train_loader.dataset, model_type="learned_closure"
    ) == ["Feq"]
    assert default_training_viz_variables(
        stabilizer.train_loader.dataset, model_type="stabilizer"
    ) == ["stability_scale"]


@pytest.mark.parametrize(
    ("config", "logging_every_n", "cadence"),
    [
        pytest.param(PlotTrainingConfig(), 100, 100, id="inherits-logging-cadence"),
        pytest.param(
            PlotTrainingConfig(step_every_n=500),
            100,
            500,
            id="own-cadence-wins",
        ),
        pytest.param(PlotTrainingConfig(enabled=False), 100, None, id="disabled"),
        pytest.param(PlotTrainingConfig(), 0, None, id="logging-off"),
    ],
)
def test_snapshot_cadence_follows_the_visualization_block(
    config: PlotTrainingConfig, logging_every_n: int, cadence: int | None
) -> None:
    assert (
        resolve_visualization_step_every_n(config, logging_step_every_n=logging_every_n)
        == cadence
    )


def test_a_snapshot_of_a_rollout_without_equilibria_plots_the_rebuilt_ones(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for(
        "testing/minimal", tmp_path=tmp_path, record_equilibria=False
    )

    log_training_snapshots(
        reconstructor=trainer.equilibrium_reconstructor,
        model=model,
        valid_dataset=trainer.validation.loaders["valid"].dataset,
        backend=get_backend("matplotlib"),
        visualization_config=PlotTrainingConfig(
            sample_index=0, channel_indices=[0, 1], save_disk=True
        ),
        plot_dir=tmp_path / "plots",
        global_step=42,
        variables=["Feq"],
        logger=trainer.logger,
    )

    assert (tmp_path / "plots" / "training" / "train_Feq_step-000042.png").is_file()


def test_a_learned_closure_snapshot_writes_figures_and_sends_them_to_the_tracker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracker = recording_tracker(monkeypatch)
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path, tracker=tracker)
    narrow(trainer.logger, LoggerClass).setup_tracker()

    log_training_snapshots(
        reconstructor=None,
        model=model,
        valid_dataset=trainer.validation.loaders["valid"].dataset,
        backend=get_backend("matplotlib"),
        visualization_config=PlotTrainingConfig(
            sample_index=0,
            channel_indices=[0, 1],
            save_disk=True,
            log_tracker=True,
            tracker_prefix="equilibrium",
        ),
        plot_dir=tmp_path / "plots",
        global_step=42,
        variables=["Feq"],
        logger=trainer.logger,
    )

    written = sorted(p.name for p in (tmp_path / "plots" / "training").iterdir())
    assert written == [
        "corr_Feq_error_step-000042.png",
        "corr_Feq_pred_step-000042.png",
        "corr_Feq_target_step-000042.png",
        "train_Feq_step-000042.png",
    ]
    assert tracker.figures == [
        ("equilibrium/Feq", 42),
        ("equilibrium_corr/Feq/pred", 42),
        ("equilibrium_corr/Feq/error", 42),
        ("equilibrium_corr/Feq/target", 42),
    ]


def test_a_snapshot_and_its_correlation_figures_share_one_plotly_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = plotly_with_a_recorded_kaleido(monkeypatch)
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path)

    log_training_snapshots(
        reconstructor=None,
        model=model,
        valid_dataset=trainer.validation.loaders["valid"].dataset,
        backend=get_backend("plotly"),
        visualization_config=PlotTrainingConfig(
            channel_indices=[0, 1], log_tracker=False
        ),
        plot_dir=tmp_path / "plots",
        global_step=42,
        variables=["Feq"],
        logger=trainer.logger,
    )

    assert [event for event, _ in calls.events] == [
        "start",
        *["image"] * 4,
        "stop",
    ]


def test_the_output_format_of_the_backend_is_the_suffix_of_every_training_figure(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path)

    log_training_snapshots(
        reconstructor=None,
        model=model,
        valid_dataset=trainer.validation.loaders["valid"].dataset,
        backend=get_backend("matplotlib", FigureOutputConfig(format="pdf")),
        visualization_config=PlotTrainingConfig(
            channel_indices=[0, 1], log_tracker=False
        ),
        plot_dir=tmp_path / "plots",
        global_step=42,
        variables=["Feq"],
        logger=trainer.logger,
    )

    written = sorted(p.name for p in (tmp_path / "plots" / "training").iterdir())
    assert written == [
        "corr_Feq_error_step-000042.pdf",
        "corr_Feq_pred_step-000042.pdf",
        "corr_Feq_target_step-000042.pdf",
        "train_Feq_step-000042.pdf",
    ]


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_a_snapshot_for_the_tracker_alone_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: BackendName
) -> None:
    tracker = recording_tracker(monkeypatch)
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path, tracker=tracker)
    narrow(trainer.logger, LoggerClass).setup_tracker()

    log_training_snapshots(
        reconstructor=None,
        model=model,
        valid_dataset=trainer.validation.loaders["valid"].dataset,
        backend=get_backend(backend),
        visualization_config=PlotTrainingConfig(
            channel_indices=[0, 1],
            save_disk=False,
            log_tracker=True,
            correlation_matrix=PlotCorrelationMatrixConfig(enabled=False),
        ),
        plot_dir=tmp_path / "plots",
        global_step=5,
        variables=["Feq"],
        logger=trainer.logger,
    )

    assert list((tmp_path / "plots" / "training").iterdir()) == []
    assert tracker.figures == [("equilibrium/Feq", 5)]
    assert tracker.figure_libraries == [backend]


def test_the_correlation_figures_can_be_switched_off(tmp_path: Path) -> None:
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path)

    log_training_snapshots(
        reconstructor=None,
        model=model,
        valid_dataset=trainer.validation.loaders["valid"].dataset,
        backend=get_backend("matplotlib"),
        visualization_config=PlotTrainingConfig(
            channel_indices=[0, 1],
            log_tracker=False,
            correlation_matrix=PlotCorrelationMatrixConfig(enabled=False),
        ),
        plot_dir=tmp_path / "plots",
        global_step=3,
        variables=["Feq"],
        logger=trainer.logger,
    )

    written = [p.name for p in (tmp_path / "plots" / "training").iterdir()]
    assert written == ["train_Feq_step-000003.png"]


def test_a_snapshot_asked_for_neither_disk_nor_tracker_draws_nothing(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path)

    log_training_snapshots(
        reconstructor=None,
        model=model,
        valid_dataset=trainer.validation.loaders["valid"].dataset,
        backend=get_backend("matplotlib"),
        visualization_config=PlotTrainingConfig(save_disk=False, log_tracker=False),
        plot_dir=tmp_path / "plots",
        global_step=1,
        variables=["Feq"],
        logger=trainer.logger,
    )

    assert list((tmp_path / "plots" / "training").iterdir()) == []


def test_a_snapshot_with_no_variables_leaves_the_plot_directory_alone(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path)

    log_training_snapshots(
        reconstructor=None,
        model=model,
        valid_dataset=trainer.validation.loaders["valid"].dataset,
        backend=get_backend("matplotlib"),
        visualization_config=PlotTrainingConfig(),
        plot_dir=tmp_path / "plots",
        global_step=1,
        variables=[],
        logger=trainer.logger,
    )

    assert not (tmp_path / "plots").exists()


def test_a_stabilizer_snapshot_plots_the_scale_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracker = recording_tracker(monkeypatch)
    trainer, model = trainer_for(
        "testing/minimal_stabilizer",
        task="train_collision",
        tmp_path=tmp_path,
        tracker=tracker,
    )
    narrow(trainer.logger, LoggerClass).setup_tracker()

    log_training_snapshots(
        reconstructor=None,
        model=model,
        valid_dataset=trainer.validation.loaders["valid"].dataset,
        backend=get_backend("matplotlib"),
        visualization_config=PlotTrainingConfig(
            sample_index=0,
            save_disk=True,
            log_tracker=True,
            tracker_prefix="stabilizer",
            correlation_matrix=PlotCorrelationMatrixConfig(enabled=False),
        ),
        plot_dir=tmp_path / "plots",
        global_step=7,
        variables=["stability_scale"],
        logger=trainer.logger,
    )

    assert (
        tmp_path / "plots" / "training" / "train_stability_scale_step-000007.png"
    ).is_file()
    assert tracker.figures == [("stabilizer/stability_scale", 7)]


def test_a_trainer_is_built_with_snapshots_configured(tmp_path: Path) -> None:
    trainer, _ = trainer_for(
        "testing/minimal",
        "plots.training.enabled=true",
        "plots.training.step_every_n=1",
        tmp_path=tmp_path,
    )

    assert trainer.snapshots.step_every_n == 1


@pytest.mark.slow
def test_a_trainer_with_snapshots_configured_writes_them_when_it_trains(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for(
        "testing/minimal",
        "plots.training.enabled=true",
        "plots.training.step_every_n=1",
        "plots.training.channel_indices=[0,1]",
        tmp_path=tmp_path,
    )
    assert trainer.snapshots.plot_dir is not None

    trainer.train(model=model)

    written = {
        p.name for p in (Path(trainer.snapshots.plot_dir) / "training").iterdir()
    }
    assert any(
        name.startswith("train_Feq_step-") and name.endswith(".png") for name in written
    )


# --- cross-direction correlation figures ---------------------------------------------


def test_plotted_channels_are_offset_by_the_reference_state_but_the_error_is_not() -> (
    None
):
    solver = lbm_solver(solver_for("testing/minimal_compressible"))
    offset = get_plot_style("Feq", solver).offset
    assert isinstance(offset, np.ndarray)
    rng = np.random.default_rng(0)
    pred = rng.standard_normal((len(offset), 5, 5))
    target = rng.standard_normal((len(offset), 5, 5))

    pred_ch, target_ch, error_ch, labels = channel_spatial_fields_for_correlation(
        pred, target, channel_indices=[0, 2], offset=offset
    )

    assert labels == [0, 2]
    np.testing.assert_allclose(pred_ch, pred[[0, 2]] - offset[[0, 2], None, None])
    np.testing.assert_allclose(target_ch, target[[0, 2]] - offset[[0, 2], None, None])
    np.testing.assert_allclose(error_ch, pred[[0, 2]] - target[[0, 2]])


def test_a_disabled_correlation_matrix_resolves_to_nothing() -> None:
    off = PlotCorrelationMatrixConfig(enabled=False)

    assert (
        resolve_correlation_matrix_config(PlotTrainingConfig(correlation_matrix=off))
        is None
    )
    assert resolve_correlation_matrix_config(PlotTrainingConfig(enabled=False)) is None
    assert resolve_correlation_matrix_config(None) is None


def test_an_absent_correlation_block_defaults_to_pearson_with_the_target() -> None:
    config = resolve_correlation_matrix_config(PlotTrainingConfig())

    assert config == PlotCorrelationMatrixConfig(
        enabled=True,
        log_target=True,
        tracker_prefix="equilibrium_corr",
        method="pearson",
    )


def test_direction_labels_come_from_the_models_lattice() -> None:
    solver = lbm_solver(solver_for("testing/minimal"))

    labels = resolve_channel_direction_labels(solver, [0, 1])

    assert labels == [
        solver.lattice.direction_label(0),
        solver.lattice.direction_label(1),
    ]


def test_training_correlation_figures_cover_pred_error_and_target_per_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracker = recording_tracker(monkeypatch)
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path, tracker=tracker)
    narrow(trainer.logger, LoggerClass).setup_tracker()
    rng = np.random.default_rng(2)
    pred = rng.standard_normal((9, 8, 8))
    target = pred + 0.1 * rng.standard_normal((9, 8, 8))

    log_training_correlation_matrices(
        field_pairs={"Feq": (pred, target)},
        variables=["Feq"],
        visualization_config=PlotTrainingConfig(
            channel_indices=[0, 1], save_disk=True, log_tracker=True
        ),
        correlation_config=PlotCorrelationMatrixConfig(
            log_target=True, tracker_prefix="equilibrium_corr", method="spearman"
        ),
        model=model,
        backend=get_backend("matplotlib"),
        plot_dir=tmp_path,
        global_step=7,
        logger=trainer.logger,
    )

    for kind in ("pred", "error", "target"):
        assert (tmp_path / "training" / f"corr_Feq_{kind}_step-000007.png").is_file()
    assert tracker.figures == [
        ("equilibrium_corr/Feq/pred", 7),
        ("equilibrium_corr/Feq/error", 7),
        ("equilibrium_corr/Feq/target", 7),
    ]


def test_a_correlation_run_without_a_target_leaves_the_target_figure_out(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path)
    rng = np.random.default_rng(3)
    pred = rng.standard_normal((9, 8, 8))

    log_training_correlation_matrices(
        field_pairs={"Feq": (pred, pred + 1.0)},
        variables=["Feq"],
        visualization_config=PlotTrainingConfig(
            channel_indices=[0, 1], log_tracker=False
        ),
        correlation_config=PlotCorrelationMatrixConfig(
            log_target=False, method="pearson"
        ),
        model=model,
        backend=get_backend("matplotlib"),
        plot_dir=tmp_path,
        global_step=1,
        logger=trainer.logger,
    )

    written = sorted(p.name for p in (tmp_path / "training").iterdir())
    assert written == [
        "corr_Feq_error_step-000001.png",
        "corr_Feq_pred_step-000001.png",
    ]


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_correlation_figures_for_the_tracker_alone_leave_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: BackendName
) -> None:
    tracker = recording_tracker(monkeypatch)
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path, tracker=tracker)
    narrow(trainer.logger, LoggerClass).setup_tracker()
    pred = np.random.default_rng(4).standard_normal((9, 8, 8))

    log_training_correlation_matrices(
        field_pairs={"Feq": (pred, pred + 1.0)},
        variables=["Feq"],
        visualization_config=PlotTrainingConfig(
            channel_indices=[0, 1], save_disk=False, log_tracker=True
        ),
        correlation_config=PlotCorrelationMatrixConfig(log_target=False),
        model=model,
        backend=get_backend(backend),
        plot_dir=tmp_path,
        global_step=3,
        logger=trainer.logger,
    )

    assert list((tmp_path / "training").iterdir()) == []
    assert tracker.figures == [
        ("equilibrium_corr/Feq/pred", 3),
        ("equilibrium_corr/Feq/error", 3),
    ]
    assert tracker.figure_libraries == [backend, backend]


def test_correlation_figures_asked_for_neither_disk_nor_tracker_are_not_drawn(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path)
    pred = np.random.default_rng(6).standard_normal((9, 8, 8))

    log_training_correlation_matrices(
        field_pairs={"Feq": (pred, pred + 1.0)},
        variables=["Feq"],
        visualization_config=PlotTrainingConfig(
            channel_indices=[0, 1], save_disk=False, log_tracker=False
        ),
        correlation_config=PlotCorrelationMatrixConfig(),
        model=model,
        backend=get_backend("matplotlib"),
        plot_dir=tmp_path,
        global_step=1,
        logger=trainer.logger,
    )

    assert not (tmp_path / "training").exists()


def test_a_correlation_map_is_drawn_with_x_horizontal_and_y_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The physical ``(nx, ny)`` fields give maps of shape ``(ny, nx)``, the layout
    every other figure draws."""
    figures: list[Figure] = saved_figures(monkeypatch)
    trainer, model = trainer_for("testing/minimal", tmp_path=tmp_path)
    nx, ny = 8, 6
    pred = np.random.default_rng(7).standard_normal((9, nx, ny))

    log_training_correlation_matrices(
        field_pairs={"Feq": (pred, pred + 1.0)},
        variables=["Feq"],
        visualization_config=PlotTrainingConfig(
            channel_indices=[0, 1], save_disk=True, log_tracker=False
        ),
        correlation_config=PlotCorrelationMatrixConfig(log_target=False),
        model=model,
        backend=get_backend("matplotlib"),
        plot_dir=tmp_path,
        global_step=1,
        logger=trainer.logger,
    )

    (axes,) = [ax for ax in figures[0].axes if ax.images]
    assert np.asarray(axes.images[0].get_array()).shape == (ny, nx)


@pytest.mark.parametrize(
    ("pred_shape", "target_shape", "is_temporal"),
    [
        pytest.param((1, 2, 3, 4), (2, 3, 4), False, id="batched-pred-single-frame"),
        pytest.param((1, 2, 3, 4), (2, 5, 3, 4), True, id="first-frame-of-a-rollout"),
    ],
)
def test_the_batch_axis_is_dropped_and_the_two_arrays_line_up(
    pred_shape: tuple[int, ...], target_shape: tuple[int, ...], is_temporal: bool
) -> None:
    pred, target = extract_plot_arrays(
        torch.ones(pred_shape),
        torch.zeros(target_shape),
        is_temporal=is_temporal,
    )

    assert pred.shape == target.shape == (2, 3, 4)


def test_a_variable_missing_from_either_side_is_left_out() -> None:
    pred = {"Feq": torch.ones(1, 2, 3, 4), "G": torch.ones(1, 2, 3, 4)}
    target = {"Feq": torch.zeros(2, 3, 4)}

    pairs = field_pairs(pred, target, ["Feq", "G", "absent"], is_temporal=False)

    assert list(pairs) == ["Feq"]
