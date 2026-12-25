# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Run the evaluation modes of a composed run config and write their results.

``neurde.apps.eval`` calls ``build_eval_context`` and ``run_eval``. The tests of
``tests/evaluation`` call them without the CLI. The file is separate from ``evaluate``
because that module only scores a loader. This file builds the model, loads its weights,
reads the data and writes the files, the figures and the tracker tables.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
import yaml
from pydantic import BaseModel

from neurde import build_solver, get_model
from neurde.checkpoints.site import CheckpointSite
from neurde.config.common.boundary_conditions import (
    BOUNDARY_CONDITIONS_ATTR,
    BoundaryConditions,
    dump_boundary_conditions_attr,
)
from neurde.config.components.evaluation import ComponentEvalConfig, ForecastConfig
from neurde.config.components.plots import PlotForecastConfig
from neurde.config.components.training import ComponentTrainConfig
from neurde.config.plain import to_plain_value
from neurde.config.run_models import NeurdeRunConfig
from neurde.config.task_models import EvalTaskConfig, task_label
from neurde.context.reload import Reload
from neurde.data.dataset_kwargs import enrich_dataset_kwargs
from neurde.data.fields_from_model import fields_from_model
from neurde.data.loading import (
    ForecastData,
    TrainingData,
    get_data,
    get_forecast,
)
from neurde.data.protocols import SizedTrainingDataset
from neurde.data.rollout.equilibrium_reconstruction import (
    EquilibriumReconstructor,
)
from neurde.data.sample import ForecastEvalEntry, predictions_from_fields
from neurde.diagnostics import (
    compute_for_forecast as compute_diagnostics_for_forecast,
)
from neurde.evaluation import Metrics
from neurde.evaluation.checkpoint import load_eval_checkpoint
from neurde.evaluation.evaluate import evaluate
from neurde.evaluation.forecast_table import forecast_table
from neurde.io.rollout.forecast_arrays import (
    ForecastSeries,
    forecast_series,
    series_arrays,
    time_arrays,
)
from neurde.io.rollout.write import (
    eval_output_filename,
    forecast_output_filename,
    resolve_configured_rollout_backend,
    write_flat_array_file,
    write_paired_forecast_file,
)
from neurde.logging import NeurdeProcessLog
from neurde.logging.trackers.base import ExperimentTracker
from neurde.runtime.distributed.process import ProcessConfig
from neurde.runtime.launch import init_launch
from neurde.simulation.access import solver_of
from neurde.simulation.rollout_results import forecast_on
from neurde.simulation.rollout_statistics import RolloutStatistics
from neurde.solver.base import BaseSolver
from neurde.solver.base.input_spec import require_recorded_derivatives
from neurde.solver.compile import apply_model_compile
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.training.amp import apply_precision_to_model, resolve_precision
from neurde.utils.fs import PathLike, as_path, ensure_dirs
from neurde.utils.tensor import tensor_to_numpy
from neurde.viz.figures.backends.base import get_backend
from neurde.viz.figures.build.comparison import ComparisonOptions
from neurde.viz.figures.evaluation import plot_evaluation_result, plot_forecast
from neurde.viz.rollout.run_from_config import render_forecast_videos

if TYPE_CHECKING:
    from neurde.config.components.evaluation import TrainingEvalConfig

type EvalModel = BaseSolver | BaseCollision[Any]


def comparison_options(run_cfg: NeurdeRunConfig) -> ComparisonOptions:
    """
    Return the options shared by the pointwise and the forecast figures.

    Args:
        run_cfg: The run config. Its ``plots`` block sets the options.

    Returns:
        The options of a comparison figure.
    """
    return ComparisonOptions(error_log_scale=run_cfg.plots.error_log_scale)


def _set_fields(config: BaseModel | None) -> dict[str, Any]:
    """
    Return the fields a config sets, one level deep.

    Nested configs stay typed.

    Args:
        config: The config to read. ``None`` has no fields.

    Returns:
        The fields whose value is not ``None``, keyed by name.
    """
    if config is None:
        return {}
    return {name: value for name, value in config if value is not None}


def _eval_dataset_kwargs(
    eval_config: ComponentEvalConfig,
    *,
    overlay: BaseModel | None = None,
    data_split: list[float] | None | object = ...,
) -> dict[str, Any]:
    # Shallow, like the train side (`enrich_dataset_kwargs`): the nested
    # ``model_discretization`` stays the typed object ``get_dataset_metadata`` reads.
    body = _set_fields(eval_config.dataset)
    if overlay is not None:
        body.update(_set_fields(overlay))
    if data_split is not ...:
        body["data_split"] = data_split
    return body


@dataclass
class EvalRunContext:
    """
    The resolved inputs of one eval run.

    Args:
        run_cfg: The composed run config.
        eval_config: The ``eval`` block of the task, which selects the evaluation modes.
        process_config: The process config of the launch: device and distribution.
        model_dtype: The dtype of the model, from the launch.
        model_type: ``collision`` for ``target=collision``, ``solver`` for
            ``target=solver``.
        chkpt_dir: The checkpoint directory of the run. ``None`` for a run that loads no
            weights (``run_cfg.loads_weights``).
        chkpt_path: The weights file that ``run_cfg.weights`` names, under ``collision`` or
            ``solver``. ``None`` for a run that loads no weights.
        results_dirs: The result directories keyed ``training``, ``evaluate`` and
            ``forecast``.
        plot_dirs: The plot directories, with the same keys.
    """

    run_cfg: NeurdeRunConfig
    eval_config: ComponentEvalConfig
    process_config: ProcessConfig
    model_dtype: torch.dtype
    model_type: Literal["collision", "solver"]
    chkpt_dir: Path | None
    chkpt_path: Path | None
    results_dirs: dict[str, Path]
    plot_dirs: dict[str, Path]


def _run_dirs(
    run_cfg: NeurdeRunConfig,
) -> tuple[Path, Path | None, dict[str, Path], dict[str, Path]]:
    """
    Resolve the directories of an eval run.

    A run that loads no weights skips the checkpoint tree: a numeric solver (no
    ``model`` and no ``weights``) or a numeric collision scored alone has no learned
    weights, so ``chkpt_dir`` is ``None`` and no ``checkpoints/`` directory is created.

    Args:
        run_cfg: The composed run config.

    Returns:
        A tuple ``(base, chkpt_dir, results_dirs, plot_dirs)``.
    """
    base = as_path(
        run_cfg.paths.run_dir
        or Path("outputs")
        / run_cfg.simulation_name.replace("/", "_")
        / task_label(run_cfg.task)
    )
    results = base / "results"
    plots = base / "plots"
    results_dirs = {
        "training": results / "training",
        "evaluate": results / "evaluate",
        "forecast": results / "forecast",
    }
    plot_dirs = {
        "training": plots / "training",
        "evaluate": plots / "evaluate",
        "forecast": plots / "forecast",
    }
    if not run_cfg.loads_weights:
        chkpt_dir = None
    else:
        chkpt_dir = base / "checkpoints"
    return base, chkpt_dir, results_dirs, plot_dirs


def build_eval_context(run_cfg: NeurdeRunConfig) -> EvalRunContext:
    """
    Build the context of an eval run from a composed run config.

    The function initializes the launch, creates the result, plot and checkpoint
    directories, and finds the weights file that ``run_cfg.weights`` names.

    Args:
        run_cfg: The composed run config. Its task must be ``eval``.

    Returns:
        The context of the run.

    Raises:
        TypeError: If the task is not an eval task.
        ValueError: If an eval of trained weights has no ``run_cfg.weights``.
    """
    task = run_cfg.task
    if not isinstance(task, EvalTaskConfig):
        raise TypeError(f"Expected an eval task, got {type(task)}")
    process_config, model_dtype = init_launch(run_cfg)
    _, chkpt_dir, results_dirs, plot_dirs = _run_dirs(run_cfg)
    dirs_to_make = [*results_dirs.values(), *plot_dirs.values()]
    if chkpt_dir is not None:
        dirs_to_make.append(chkpt_dir)
    ensure_dirs(dirs_to_make)
    model_type: Literal["collision", "solver"] = (
        "collision" if task.target == "collision" else "solver"
    )
    chkpt_path = None
    if run_cfg.loads_weights:
        if not run_cfg.weights:
            raise ValueError(
                f"{task_label(task)} evaluates trained weights: set "
                "weights.<component>=<a checkpoint file or a training run> "
                "(weights.solver for a train_solver run, weights.collision for a "
                "collision, weights.<label> for a closure), or leave out model= for "
                "the numeric baseline"
            )
        # What names the solver as a whole; a solver run may name only its
        # parts.
        chkpt_path = run_cfg.weights.get(model_type)
    return EvalRunContext(
        run_cfg=run_cfg,
        eval_config=task.eval,
        process_config=process_config,
        model_dtype=model_dtype,
        model_type=model_type,
        chkpt_dir=chkpt_dir,
        chkpt_path=chkpt_path,
        results_dirs=results_dirs,
        plot_dirs=plot_dirs,
    )


def _train_dataset_split(ctx: EvalRunContext) -> list[float] | None:
    """
    Return the train, valid and test split of the run that wrote the checkpoint.

    The checkpoint store saves ``train_config.yaml`` beside the checkpoint, and the
    split is read from it. The split is ``None`` when there is no checkpoint, as the
    numeric baseline trained on nothing.

    Args:
        ctx: The eval context.

    Returns:
        The split fractions, or ``None``.

    Raises:
        FileNotFoundError: If the checkpoint has no ``train_config.yaml``.
    """
    if ctx.chkpt_path is None:
        return None
    record = ctx.chkpt_path.parent / "configs" / "train_config.yaml"
    if not record.is_file():
        raise FileNotFoundError(
            f"{record} is missing, so the split the checkpoint trained on is unknown: "
            "set task.eval.dataset.data_split=[train, valid, test], or "
            "task.eval.training_eval=null to skip the metrics"
        )
    train = ComponentTrainConfig.model_validate(yaml.safe_load(record.read_text()))
    return None if train.dataset is None else train.dataset.data_split


def _build_model(ctx: EvalRunContext, *, logger: NeurdeProcessLog) -> EvalModel:
    eval_config = ctx.eval_config
    dataset_cfg = _eval_dataset_kwargs(eval_config)
    datasets = _get_data(ctx, logger=logger, dataset_kwargs=dataset_cfg)
    model_discretization = datasets.metadata.model_discretization
    compile = ctx.run_cfg.launch.compile
    # Same ordering as train: cast AMP targets before the first compile capture.
    precision = resolve_precision(
        ctx.run_cfg.precision,
        model_type=ctx.model_type,
        device=ctx.process_config.device,
        logger=logger,
    )
    defer_compile = compile and precision.mixed
    # What the dataset was written in, which the model's units convert from.
    reload = Reload.from_dataset(
        case_units=ctx.run_cfg.simulation.units,
        stored_units=datasets.metadata.units,
        characteristic_scales=datasets.metadata.characteristic_scales,
        dataset_label=ctx.run_cfg.simulation.id,
    )
    # Spatial decomposition is never built for train/eval: see
    # docs/notes/issues/train_eval_domain_decomposition_is_never_built.md.
    model: EvalModel
    site = CheckpointSite(ctx.chkpt_dir)
    if ctx.model_type == "collision":
        model = get_model(
            "collision",
            ctx.run_cfg,
            discretization=model_discretization,
            reload=reload,
            compile=compile and not defer_compile,
            process_config=ctx.process_config,
            logger=logger,
            site=site,
        )
    else:
        model = build_solver(
            ctx.run_cfg,
            discretization=model_discretization,
            reload=reload,
            compile=compile and not defer_compile,
            process_config=ctx.process_config,
            logger=logger,
            site=site,
        )
    if ctx.run_cfg.loads_weights:
        load_eval_checkpoint(
            model,
            chkpt_path=ctx.chkpt_path,
            expect_checkpoint=ctx.chkpt_path is not None,
        )
    apply_precision_to_model(model, precision, model_type=ctx.model_type, logger=logger)
    if defer_compile:
        apply_model_compile(model, logger=logger)
    model.eval()
    return model


def _get_data(
    ctx: EvalRunContext,
    *,
    logger: NeurdeProcessLog,
    dataset_kwargs: Mapping[str, Any],
) -> TrainingData:
    """
    Open the data of an eval and refuse a collision that needs a field it lacks.

    A collision has no grid on its own. One that reads a derived field, such as the
    vorticity, needs a rollout that recorded it. The check raises ``ValueError``.

    Args:
        ctx: The context of the run.
        logger: The process logger.
        dataset_kwargs: The dataset block of the eval.

    Returns:
        The datasets and their metadata.
    """
    body = dict(dataset_kwargs)
    data = get_data(
        case_id=ctx.run_cfg.simulation.id,
        model_type=ctx.model_type,
        data_root=ctx.run_cfg.paths.data_root,
        num_workers=ctx.run_cfg.launch.num_data_workers,
        num_prefetch=ctx.run_cfg.launch.num_prefetch,
        is_train=False,
        process_config=ctx.process_config,
        dtype=ctx.model_dtype,
        logger=logger,
        **enrich_dataset_kwargs(ctx.run_cfg, body),
    )
    collision = ctx.run_cfg.collision
    if ctx.model_type == "collision" and collision is not None:
        require_recorded_derivatives(
            collision,
            data.metadata.recorded_observables,
            weights_name="collision",
            case_id=ctx.run_cfg.simulation.id,
        )
    return data


def _get_forecast(
    ctx: EvalRunContext,
    *,
    logger: NeurdeProcessLog,
    forecast: ForecastConfig,
    dataset_kwargs: Mapping[str, Any],
) -> ForecastData:
    body = dict(dataset_kwargs)
    return get_forecast(
        model_type=ctx.model_type,
        data_root=ctx.run_cfg.paths.data_root,
        forecast=forecast,
        dtype=ctx.model_dtype,
        logger=logger,
        **enrich_dataset_kwargs(ctx.run_cfg, body),
    )


def run_eval(
    ctx: EvalRunContext,
    *,
    tracker: ExperimentTracker,
    logger: NeurdeProcessLog | None = None,
) -> None:
    """
    Run the evaluation modes that ``task.eval`` configures, on the model it builds.

    * ``training_eval``: the metrics of ``training_eval.evaluation`` one step ahead,
      averaged over each split of the data and saved as ``metric_evals_<split>``.
    * ``evaluate`` (pointwise): the prediction and the target of the samples at
      ``evaluate.times``, drawn side by side and saved as ``evaluations``.
    * ``forecast``: open-loop rollouts from each start of ``forecast.times``, saved as
      ``forecast_t0-<start>`` with the diagnostics of ``forecast.diagnostics``. Their
      comparison video follows when ``plots.video`` is enabled. The function also sends
      each start to ``tracker`` as the table ``forecast/t0-<start>``. The table has one
      row for each horizon (see :func:`neurde.evaluation.forecast_table.forecast_table`).
      The function logs the steps of the rollout beside it.

    On several ranks, the ranks split the samples of ``training_eval`` and share its
    means. Every rank runs each pointwise sample and each forecast, because a rollout
    holds collectives. The master rank alone writes the files, the plots and the videos,
    and reports to the tracker.

    Args:
        ctx: The context of the run.
        tracker: The experiment tracker that receives the forecast tables and scalars.
        logger: The process logger. ``None`` creates one named ``neurde.eval``.

    Raises:
        TypeError: If a forecast is configured and the model is not a solver.
    """
    if logger is None:
        logger = NeurdeProcessLog("neurde.eval", ctx.process_config)
    eval_config = ctx.eval_config
    model = _build_model(ctx, logger=logger)

    training_block = eval_config.training_eval
    if training_block is not None:
        _run_training_eval(ctx, model, training_block, logger=logger)

    if eval_config.evaluate is not None:
        _run_pointwise_eval(ctx, model, logger=logger)

    if eval_config.forecast is not None:
        if not isinstance(model, BaseSolver):
            raise TypeError("forecast eval rolls out a solver")
        _run_forecast_eval(ctx, model, logger=logger, tracker=tracker)


def _save_eval_yaml(results_dir: PathLike, eval_config: ComponentEvalConfig) -> None:
    with open(as_path(results_dir) / "hydra_eval.yaml", "w") as file:
        yaml.dump(
            to_plain_value(eval_config),
            file,
            sort_keys=False,
            default_flow_style=False,
        )


def _run_training_eval(
    ctx: EvalRunContext,
    model: EvalModel,
    training_block: TrainingEvalConfig,
    *,
    logger: NeurdeProcessLog,
) -> None:
    results_dir = ctx.results_dirs["training"]
    plot_dir = ctx.plot_dirs["training"]
    ensure_dirs((results_dir, plot_dir))
    if ctx.process_config.is_master:
        _save_eval_yaml(results_dir, ctx.eval_config)

    dataset_cfg = _eval_dataset_kwargs(ctx.eval_config, overlay=training_block.dataset)
    if dataset_cfg.get("data_split") is None:
        split = _train_dataset_split(ctx)
        if split is not None:
            dataset_cfg["data_split"] = split

    datasets = _get_data(ctx, logger=logger, dataset_kwargs=dataset_cfg)
    io_backend = resolve_configured_rollout_backend(
        ctx.run_cfg.io, hint_path=datasets.metadata.dataset_path
    )
    eval_fxns = None
    metrics_cfg = training_block.evaluation or ctx.eval_config.evaluation
    if metrics_cfg is None:
        raise ValueError("eval training mode requires evaluation metrics in config")

    for label, (dataset, data_loader) in datasets.splits.items():
        if eval_fxns is None:
            eval_fxns = Metrics(
                metrics_cfg,
                solver_of(model).context.grid.D,
                dataset.is_temporal,
                model.numeric.device,
            )
        eval_results = evaluate(
            model,
            data_loader,
            eval_fxns,
            ctx.process_config,
            equilibrium_reconstructor=EquilibriumReconstructor.for_dataset(
                dataset, logger
            ),
        )
        if ctx.process_config.is_master:
            filename = results_dir / eval_output_filename(
                f"metric_evals_{label}", io_backend
            )
            print(f"Saving eval function results: {filename}")
            write_flat_array_file(
                filename,
                {key: np.asarray(value) for key, value in eval_results.items()},
                backend=io_backend,
                io_config=ctx.run_cfg.io,
                layout_profile="eval_metrics",
            )


def _run_pointwise_eval(
    ctx: EvalRunContext, model: EvalModel, *, logger: NeurdeProcessLog
) -> None:
    eval_config = ctx.eval_config
    evaluate_cfg = eval_config.evaluate
    assert evaluate_cfg is not None
    results_dir = ctx.results_dirs["evaluate"]
    plot_dir = ctx.plot_dirs["evaluate"]
    ensure_dirs((results_dir, plot_dir))
    if ctx.process_config.is_master:
        _save_eval_yaml(results_dir, eval_config)
    options = comparison_options(ctx.run_cfg)
    plot_backend = get_backend(ctx.run_cfg.plots.backend, ctx.run_cfg.plots.output)

    dataset_cfg = _eval_dataset_kwargs(
        eval_config, overlay=evaluate_cfg.dataset, data_split=None
    )

    datasets = _get_data(ctx, logger=logger, dataset_kwargs=dataset_cfg)
    io_backend = resolve_configured_rollout_backend(
        ctx.run_cfg.io, hint_path=datasets.metadata.dataset_path
    )
    dataset, _ = next(iter(datasets.splits.values()))
    if not isinstance(dataset, SizedTrainingDataset):
        raise TypeError(
            "pointwise eval reads samples by index: it needs a map-style dataset"
        )
    is_master = ctx.process_config.is_master
    filename = results_dir / eval_output_filename("evaluations", io_backend)
    pointwise_arrays: dict[str, np.ndarray] = {}
    reconstructor = EquilibriumReconstructor.for_dataset(dataset, logger)
    with plot_backend.session():
        for idx in evaluate_cfg.times or []:
            sample = dataset[idx].to(ctx.process_config.device)
            if reconstructor is not None:
                sample = reconstructor.complete_unbatched(model, sample)
            input_dists = {
                key: torch.unsqueeze(val, 0) for key, val in sample.input.dists.items()
            }
            input_mesoscopic = {
                key: torch.unsqueeze(val, 0)
                for key, val in sample.input.mesoscopic.items()
            }
            input_observables = {
                key: torch.unsqueeze(val, 0)
                for key, val in sample.input.observables.items()
            }
            target_dists = sample.target.dists
            target_mesoscopic = sample.target.mesoscopic
            target_observables = sample.target.observables
            fields = fields_from_model(
                model,
                dists=input_dists,
                mesoscopic=input_mesoscopic,
                observables=input_observables,
                units=sample.units,
            )
            with torch.no_grad():
                if ctx.model_type == "solver":
                    model(fields, pred_length=1, record_forecast=True)
                else:
                    model(fields)
                preds = predictions_from_fields(fields)
            eval_dists = evaluate_cfg.dists or []
            eval_variables = evaluate_cfg.observables or []
            eval_mesoscopic = evaluate_cfg.mesoscopic or []
            save_loop = [
                (eval_dists, preds.dists, target_dists),
                (eval_variables, preds.observables, target_observables),
                (eval_mesoscopic, preds.mesoscopic, target_mesoscopic),
            ]
            for labels, preds, targets in save_loop:
                if not is_master:
                    continue
                for lbl in labels:
                    if lbl not in preds:
                        raise KeyError(
                            f"task.eval.evaluate names {lbl!r}, which the "
                            f"{ctx.model_type} does not write (it writes {sorted(preds)})"
                        )
                    pred_tensor = preds[lbl][0]
                    target_tensor = targets[lbl]
                    if dataset.is_temporal:
                        target_tensor = target_tensor[:, 0]
                    if (
                        pred_tensor.ndim == target_tensor.ndim + 1
                        and pred_tensor.shape[1] == 1
                    ):
                        pred_tensor = pred_tensor[:, 0]
                    pred_data = tensor_to_numpy(pred_tensor)
                    target_data = tensor_to_numpy(target_tensor)
                    pointwise_arrays[f"{lbl}/pred_{idx}"] = pred_data
                    pointwise_arrays[f"{lbl}/target_{idx}"] = target_data
                    plot_evaluation_result(
                        pred_data=pred_data,
                        target_data=target_data,
                        label=lbl,
                        model=model,
                        backend=plot_backend,
                        plot_dir=plot_dir,
                        filename=f"eval_{lbl}_{idx}",
                        options=options,
                    )
    if is_master:
        print(f"Saving evaluation results: {filename}")
        write_flat_array_file(
            filename,
            pointwise_arrays,
            backend=io_backend,
            io_config=ctx.run_cfg.io,
            layout_profile="eval_pointwise",
        )


class ForecastRolloutStoppedError(RuntimeError):
    """
    A forecast rollout that stopped before it reached any requested horizon.

    The error also covers a rollout that did not report the horizons it recorded.
    """


def _reached_forecast_horizons(
    requested: list[int],
    stats: RolloutStatistics,
    *,
    start_idx: int,
    logger: NeurdeProcessLog | None = None,
) -> list[int]:
    """
    Return the horizons the rollout recorded, not the ones it was asked for.

    A rollout that goes non-finite, hits a walltime limit or stops on a control signal
    never reaches its later horizons. Its tape is then shorter than the request. Pairing
    it with the targets position by position compares a prediction against the wrong
    horizon without a message. The function logs a warning for the horizons that the
    rollout missed.

    Args:
        requested: The horizons that the forecast asked for.
        stats: The statistics of the rollout.
        start_idx: The start of the forecast, named in the messages.
        logger: The logger for the warning. ``None`` logs none.

    Returns:
        The requested horizons that the rollout recorded, in the order requested.

    Raises:
        ForecastRolloutStoppedError: If the rollout does not report its recorded
            horizons, or recorded none of the requested ones.
    """
    reached = stats.recorded_forecast_steps
    if reached is None:
        raise ForecastRolloutStoppedError(
            "the rollout did not report which forecast horizons it recorded"
        )
    reached = [step for step in requested if step in set(reached)]
    if not reached:
        raise ForecastRolloutStoppedError(
            f"forecast from t0={start_idx} recorded no requested horizon "
            f"({requested}): the rollout stopped after "
            f"{stats.accepted_steps} accepted steps with "
            f"stop_reason={stats.stop_reason!r}"
        )
    missed = [step for step in requested if step not in set(reached)]
    if missed and logger is not None:
        logger.warning(
            "Forecast from t0=%s reached horizons %s but not %s: the rollout "
            "stopped after %s accepted steps with stop_reason=%r. The saved "
            "forecast covers the reached horizons only.",
            start_idx,
            reached,
            missed,
            stats.accepted_steps,
            stats.stop_reason,
        )
    return reached


def _forecast_rollout_attrs(
    requested: list[int],
    reached: list[int],
    stats: RolloutStatistics,
    boundary_conditions: BoundaryConditions,
) -> dict[str, str]:
    """Return the file attributes: how the rollout ended and on which domain."""
    rollout = stats
    return {
        BOUNDARY_CONDITIONS_ATTR: dump_boundary_conditions_attr(boundary_conditions),
        "neurde_forecast_requested_horizons": json.dumps(requested),
        "neurde_forecast_reached_horizons": json.dumps(reached),
        "neurde_rollout_accepted_steps": str(rollout.accepted_steps),
        "neurde_rollout_stop_reason": str(rollout.stop_reason),
    }


def _plot_horizons(
    plot_config: PlotForecastConfig,
    entries: Sequence[ForecastEvalEntry],
    *,
    logger: NeurdeProcessLog,
) -> dict[int, list[int]]:
    """
    Choose the horizons that the forecast plots draw, for each start of a forecast.

    ``plots.forecast.pred_lengths`` picks them. Without it every horizon is drawn.
    A configured horizon that is no forecast horizon of the start is not drawn, and the
    function logs a warning that names it.

    Args:
        plot_config: The ``plots.forecast`` block.
        entries: The forecast windows, one for each start.
        logger: Receives the warning.

    Returns:
        The horizons to draw, by start index.

    Raises:
        ValueError: If no configured horizon is a forecast horizon of a start. The
            message names the configured and the available horizons.
    """
    drawn: dict[int, list[int]] = {}
    for entry in entries:
        available = sorted(set(entry.pred_lengths))
        configured = plot_config.pred_lengths or None
        if configured is None:
            drawn[entry.start_idx] = available
            continue
        horizons = [step for step in configured if step in available]
        if not horizons:
            raise ValueError(
                f"plots.forecast.pred_lengths {sorted(set(configured))} holds no "
                f"forecast horizon of t0={entry.start_idx}: its horizons are "
                f"{available}"
            )
        if len(horizons) < len(configured):
            logger.warning(
                "plots.forecast.pred_lengths %s are not forecast horizons %s from "
                "t0=%s and are not drawn",
                sorted(set(configured) - set(available)),
                available,
                entry.start_idx,
            )
        drawn[entry.start_idx] = horizons
    return drawn


def drawn_horizons(
    chosen: list[int],
    reached: list[int],
    *,
    start_idx: int,
    logger: NeurdeProcessLog,
) -> list[int]:
    """
    Return the horizons that a forecast draws, out of the ones the rollout reached.

    A rollout that stopped early may reach none of the horizons that
    ``plots.forecast.pred_lengths`` chose. The function then draws every reached horizon
    and logs a warning that names the chosen and the reached ones.

    Args:
        chosen: The horizons that the plot config picks for the start.
        reached: The horizons that the rollout recorded.
        start_idx: The start of the forecast, named in the warning.
        logger: Receives the warning.

    Returns:
        The chosen horizons that the rollout reached, or all reached horizons when it
        reached none of the chosen ones.
    """
    drawn = [step for step in chosen if step in reached]
    if drawn:
        return drawn
    logger.warning(
        "Forecast from t0=%s reached none of the plotted horizons %s: the plots draw "
        "the reached horizons %s instead.",
        start_idx,
        chosen,
        reached,
    )
    return reached


def _run_forecast_eval(
    ctx: EvalRunContext,
    model: BaseSolver,
    *,
    logger: NeurdeProcessLog,
    tracker: ExperimentTracker,
) -> None:
    eval_config = ctx.eval_config
    forecast_cfg = eval_config.forecast
    assert forecast_cfg is not None
    results_dir = ctx.results_dirs["forecast"]
    plot_dir = ctx.plot_dirs["forecast"]
    ensure_dirs((results_dir, plot_dir))
    is_master = ctx.process_config.is_master
    if is_master:
        _save_eval_yaml(results_dir, eval_config)
        print("Evaluating Forecast Results")
        print(f"\tPlot results: {plot_dir}")

    dataset_cfg = _eval_dataset_kwargs(
        eval_config, overlay=forecast_cfg.dataset, data_split=None
    )

    datasets = _get_forecast(
        ctx,
        logger=logger,
        forecast=forecast_cfg,
        dataset_kwargs=dataset_cfg,
    )

    plots = ctx.run_cfg.plots
    plot_backend = get_backend(plots.backend, plots.output)
    options = comparison_options(ctx.run_cfg)
    forecast_plots = plots.forecast
    video = plots.video

    io_hint = datasets.metadata.dataset_path
    io_backend = resolve_configured_rollout_backend(ctx.run_cfg.io, hint_path=io_hint)

    plot_horizons = (
        {}
        if forecast_plots is None
        else _plot_horizons(forecast_plots, datasets.forecasts, logger=logger)
    )

    written: list[Path] = []
    for entry in datasets.forecasts:
        all_record_steps = sorted(set(entry.pred_lengths))

        batch = entry.batch.to(model.numeric.device)
        if datasets.reconstructor is not None:
            batch = datasets.reconstructor.complete_forecast(model, batch)
        start_idx = entry.start_idx

        with torch.no_grad():
            fields = fields_from_model(
                model,
                dists=batch.input.dists,
                mesoscopic=batch.input.mesoscopic,
                observables=batch.input.observables,
                units=batch.units,
            )
            # The solver's forward returns the time-stacked forecast tape
            # (dists / observables); live ``fields`` stay at the final step only.
            forecast = model(
                fields,
                pred_length=int(np.amax(all_record_steps)),
                record_forecast=True,
                record_forecast_steps=all_record_steps,
            )
            results_dists, results_variables = forecast_on(forecast)
        if not is_master:
            continue
        rollout_stats = model.rollout_stats
        requested_record_steps = all_record_steps
        all_record_steps = _reached_forecast_horizons(
            requested_record_steps,
            rollout_stats,
            start_idx=start_idx,
            logger=logger,
        )
        rollout_attrs = _forecast_rollout_attrs(
            requested_record_steps,
            all_record_steps,
            rollout_stats,
            ctx.run_cfg.simulation.boundary_conditions,
        )
        plot_pred_lengths = drawn_horizons(
            plot_horizons.get(entry.start_idx, all_record_steps),
            all_record_steps,
            start_idx=start_idx,
            logger=logger,
        )
        filename = as_path(results_dir) / forecast_output_filename(
            start_idx, io_backend
        )
        print(f"Saving forecast results for {start_idx}: {filename}")
        arrays: dict[str, np.ndarray] = {}
        series_of: dict[str, dict[str, ForecastSeries]] = {}
        for source, pred, targets in (
            ("dists", results_dists, batch.targets.dists),
            ("observables", results_variables, batch.targets.observables),
        ):
            series_of[source] = series = forecast_series(
                pred, targets, all_record_steps
            )
            arrays |= series_arrays(series, source=source)
            if forecast_plots is not None:
                plot_forecast(
                    series,
                    record_steps=all_record_steps,
                    plot_steps=plot_pred_lengths,
                    plot_dir=plot_dir,
                    start_idx=start_idx,
                    model=model,
                    backend=plot_backend,
                    options=options,
                    heatmap=forecast_plots.heatmap,
                    line_outs=forecast_plots.line_out,
                )
        arrays |= time_arrays(
            results_variables, batch.targets.observables, all_record_steps
        )

        diagnostics = None
        diagnostic_names = forecast_cfg.diagnostics or []
        if diagnostic_names:
            model_grid = datasets.metadata.model_discretization
            if model_grid is None or model_grid.spatial.resolution is None:
                raise ValueError(
                    "forecast diagnostics need the grid spacing the data was written on"
                )
            diagnostics = compute_diagnostics_for_forecast(
                results_variables,
                batch.targets.observables,
                all_record_steps,
                diagnostic_names,
                spacing=model_grid.spatial.resolution,
                non_periodic_axes=ctx.run_cfg.simulation.boundary_conditions.non_periodic_axes(
                    len(model_grid.spatial.require_grid())
                ),
            )

        write_paired_forecast_file(
            filename,
            arrays=arrays,
            backend=io_backend,
            discretization=datasets.metadata.data_discretization,
            diagnostics=diagnostics,
            all_record_steps=all_record_steps if diagnostics is not None else None,
            rollout_attrs=rollout_attrs,
            io_config=ctx.run_cfg.io,
        )
        written.append(filename)
        # After the file: a tracker that fails must not cost the forecast it reports.
        columns, rows = forecast_table(
            series_of["observables"], all_record_steps, diagnostics or {}
        )
        tracker.log_table(f"forecast/t0-{start_idx}", columns, rows)
        tracker.log_run_scalars(
            {
                f"forecast/t0-{start_idx}/accepted_steps": rollout_stats.accepted_steps,
                f"forecast/t0-{start_idx}/horizons_requested": len(
                    requested_record_steps
                ),
                f"forecast/t0-{start_idx}/horizons_reached": len(all_record_steps),
            }
        )
        if diagnostics is not None:
            print(
                f"Saved {len(diagnostic_names)} diagnostic(s) to "
                f"{filename}: {diagnostic_names}"
            )
    if is_master and video is not None and video.enabled:
        render_forecast_videos(
            written,
            video=video,
            backend=plot_backend,
            plot_dir=plot_dir,
            logger=logger,
        )
