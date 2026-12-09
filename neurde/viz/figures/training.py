# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Training-time field visualization: the closure and stabilizer pretrain snapshots.

A snapshot plots the prediction of the model in training next to its target for one
validation sample. This module slices the two into plottable arrays and draws them. It
logs the figures to disk and to the experiment tracker.

The trainer calls it during training through ``neurde.training.snapshots``. It stays
apart from the evaluation figures of ``evaluation.py``, which it imports.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from neurde.config.components.plots import (
    PlotCorrelationMatrixConfig,
    PlotTrainingConfig,
)
from neurde.data.fields_from_model import fields_from_model
from neurde.data.protocols import SizedTrainingDataset
from neurde.data.sample import predictions_from_fields
from neurde.logging.experiment import LoggerClass
from neurde.simulation.access import lattice_of, solver_of
from neurde.solver.base import BaseSolver
from neurde.utils.fs import PathLike, as_path, ensure_dir
from neurde.utils.tensor import tensors_to_device, unsqueeze_batch_dim
from neurde.viz.figures.backends.base import Backend
from neurde.viz.figures.build.comparison import (
    ComparisonOptions,
    flatten_non_spatial_axes,
)
from neurde.viz.figures.build.correlation import (
    correlation_figure,
    spatial_correlation_matrix,
)
from neurde.viz.figures.evaluation import (
    PlotModel,
    apply_plot_offset,
    evaluation_figure,
    get_plot_style,
)
from neurde.viz.figures.spec import PREDICTION, TARGET

if TYPE_CHECKING:
    from neurde.data.protocols import SupervisedTrainingDataset
    from neurde.data.rollout.equilibrium_reconstruction import (
        EquilibriumReconstructor,
    )
    from neurde.logging import NeurdeProcessLog


def resolve_visualization_step_every_n(
    visualization_config: PlotTrainingConfig | None,
    *,
    logging_step_every_n: int,
) -> int | None:
    """
    Return the snapshot cadence in optimizer steps.

    Args:
        visualization_config: The ``plots.training`` block, or ``None`` when absent.
        logging_step_every_n: Cadence that applies when the block sets no
            ``step_every_n``.

    Returns:
        The cadence, or ``None`` when snapshots are off: the block is absent or
        disabled, or the cadence is not positive.
    """
    if visualization_config is None or not visualization_config.enabled:
        return None
    raw = visualization_config.step_every_n
    cadence = logging_step_every_n if raw is None else raw
    if cadence <= 0:
        return None
    return cadence


def resolve_visualization_variables(
    visualization_config: PlotTrainingConfig | None,
    *,
    default_variables: list[str] | None,
) -> list[str]:
    """
    Return the field keys to plot from ``plots.training``.

    The configured ``variables`` win. Otherwise the defaults apply.

    Args:
        visualization_config: The ``plots.training`` block, or ``None`` when absent.
        default_variables: Keys to plot when the block lists none.

    Returns:
        The keys. The list is empty when the block is absent or disabled, or no key is
        set.
    """
    if visualization_config is None or not visualization_config.enabled:
        return []
    variables = visualization_config.variables
    if variables:
        return list(variables)
    if default_variables:
        return list(default_variables)
    return []


def default_training_viz_variables(
    dataset: SupervisedTrainingDataset,
    *,
    model_type: str | None,
) -> list[str]:
    """
    Return the default snapshot fields from the train dataset for a model type.

    A stabilizer plots the keys of ``target_mesoscopic`` when the dataset has some, and
    ``stability_scale`` otherwise. Any other type plots the entries of ``target_dists``.

    Args:
        dataset: The supervised training dataset.
        model_type: The type of the model in training. ``"stabilizer"`` selects the
            mesoscopic targets.

    Returns:
        The field keys.
    """
    if model_type == "stabilizer":
        meso = getattr(dataset, "target_mesoscopic", None) or {}
        if isinstance(meso, dict) and meso:
            return list(meso.keys())
        return ["stability_scale"]
    dists = getattr(dataset, "target_dists", None) or {}
    if isinstance(dists, dict):
        return list(dists.keys())
    if isinstance(dists, (list, tuple)):
        return list(dists)
    return []


def extract_plot_arrays(
    pred_tensor: torch.Tensor,
    target_tensor: torch.Tensor,
    *,
    is_temporal: bool,
) -> tuple[Any, Any]:
    """
    Slice batched tensors for side-by-side plotting, as the pointwise eval does.

    The function takes index 0 of the leading axis of the prediction. For a temporal
    target, it takes index 0 of axis 1. It then drops a leading axis of size 1 of the
    prediction if the prediction has one more axis than the target.

    Args:
        pred_tensor: Batched prediction.
        target_tensor: Batched target.
        is_temporal: Whether the target has a time axis before the batch axis.

    Returns:
        The prediction and the target as numpy arrays.
    """
    pred = pred_tensor.detach().cpu()
    target = target_tensor.detach().cpu()
    if pred.ndim >= 1:
        pred = pred[0]
    if is_temporal and target.ndim >= 2:
        target = target[:, 0]
    if pred.ndim == target.ndim + 1 and pred.shape[0] == 1:
        pred = pred[0]
    return pred.numpy(), target.numpy()


def field_pairs(
    pred: Mapping[str, torch.Tensor],
    target: Mapping[str, torch.Tensor],
    variables: Iterable[str],
    *,
    is_temporal: bool,
) -> dict[str, tuple[Any, Any]]:
    """
    Build the ``(prediction, target)`` arrays of each variable for plotting.

    The correlation figures use the same pairs. A variable that is missing in either
    mapping is skipped.

    Args:
        pred: Predicted tensors by field name.
        target: Target tensors by field name.
        variables: Field names to pair.
        is_temporal: Whether the targets have a time axis before the batch axis.

    Returns:
        The array pair of each variable, by name (see :func:`extract_plot_arrays`).
    """
    pairs: dict[str, tuple[Any, Any]] = {}
    for variable in variables:
        if variable not in pred or variable not in target:
            continue
        pairs[variable] = extract_plot_arrays(
            pred[variable],
            target[variable],
            is_temporal=is_temporal,
        )
    return pairs


def log_training_snapshots(
    *,
    model: PlotModel,
    valid_dataset: SupervisedTrainingDataset,
    visualization_config: PlotTrainingConfig,
    backend: Backend,
    plot_dir: PathLike,
    global_step: int,
    variables: list[str],
    logger: NeurdeProcessLog | LoggerClass,
    reconstructor: EquilibriumReconstructor | None,
) -> None:
    """
    Forward a fixed validation sample and log prediction, target and error plots.

    The function works for learned closure (population targets) and for stabilizer
    (``stability_scale`` mesoscopic targets). The prediction is the merge of the
    predictions that the model leaves in its fields
    (:func:`~neurde.data.sample.predictions_from_fields`). The target is
    :meth:`~neurde.data.sample.PhysicsBuckets.merge` of the sample target.

    The backend renders each figure once. With ``save_disk`` the figure goes to
    ``<plot_dir>/training/``. With ``log_tracker`` it goes straight from memory to the
    experiment tracker at ``global_step`` under ``{tracker_prefix}/{variable}``. The
    cross-direction correlation figures (``correlation_matrix``) follow the same rule.
    The function returns at once when ``variables`` is empty.

    Args:
        model: The model in training.
        valid_dataset: Map-style validation dataset. The sample index of the config is
            clipped to its length.
        visualization_config: The ``plots.training`` block.
        backend: The backend that draws and saves the figures.
        plot_dir: Root directory of the figures.
        global_step: Optimizer step, in the file names and as the tracker step.
        variables: Field keys to plot.
        logger: The process logger. Only a ``LoggerClass`` receives figures.
        reconstructor: Completes the sample through ``complete_unbatched`` before the
            forward pass. ``None`` skips that.

    Raises:
        TypeError: If ``valid_dataset`` is not a map-style dataset.
    """
    if not variables:
        return
    if not isinstance(valid_dataset, SizedTrainingDataset):
        raise TypeError(
            "training snapshots need a map-style validation dataset, got "
            f"{type(valid_dataset).__name__}"
        )

    sample_index = visualization_config.sample_index
    sample_index = max(0, min(sample_index, len(valid_dataset) - 1))
    sample = valid_dataset[sample_index]
    if reconstructor is not None:
        sample = reconstructor.complete_unbatched(model, sample)

    device = next(model.parameters()).device
    input_dists = tensors_to_device(unsqueeze_batch_dim(sample.input.dists), device)
    input_mesoscopic = tensors_to_device(
        unsqueeze_batch_dim(sample.input.mesoscopic), device
    )
    input_observables = tensors_to_device(
        unsqueeze_batch_dim(sample.input.observables), device
    )

    is_temporal = bool(getattr(valid_dataset, "is_temporal", False))
    options = ComparisonOptions(
        channel_indices=visualization_config.channel_indices or None,
        line_out=visualization_config.line_out,
    )

    out_root = ensure_dir(as_path(plot_dir) / "training")
    save_disk = visualization_config.save_disk
    log_tracker = visualization_config.log_tracker
    tracker_prefix = visualization_config.tracker_prefix

    model.eval()
    with torch.no_grad():
        fields = fields_from_model(
            model,
            dists=input_dists,
            mesoscopic=input_mesoscopic,
            observables=input_observables,
            units=sample.units,
        )
        # A solver or a surrogate keeps its forecast on the carrier only when asked; a
        # component trained on its own has no horizon and writes its predictions.
        if isinstance(solver_of(model), BaseSolver):
            model(fields, record_forecast=True)
        else:
            model(fields)
    model.train()

    pred_fields = predictions_from_fields(fields).merge()
    target_fields = sample.target.merge()

    pairs = field_pairs(
        pred_fields,
        target_fields,
        variables,
        is_temporal=is_temporal,
    )
    with backend.session():
        for variable, (pred_data, target_data) in pairs.items():
            if not (save_disk or log_tracker):
                break
            figure = backend.render(
                evaluation_figure(
                    pred_data=pred_data,
                    target_data=target_data,
                    label=variable,
                    model=model,
                    options=options,
                )
            )
            try:
                if save_disk:
                    filename = f"train_{variable}_step-{global_step:06d}"
                    backend.save(figure, backend.output.path(out_root, filename))
                if log_tracker and isinstance(logger, LoggerClass):
                    logger.log_figure(
                        figure,
                        key=f"{tracker_prefix}/{variable}",
                        step=global_step,
                    )
            finally:
                backend.close(figure)

        corr_cfg = resolve_correlation_matrix_config(visualization_config)
        if corr_cfg is not None:
            log_training_correlation_matrices(
                field_pairs=pairs,
                variables=variables,
                visualization_config=visualization_config,
                correlation_config=corr_cfg,
                model=model,
                backend=backend,
                plot_dir=plot_dir,
                global_step=global_step,
                logger=logger,
            )


def resolve_correlation_matrix_config(
    visualization_config: PlotTrainingConfig | None,
) -> PlotCorrelationMatrixConfig | None:
    """
    Return the spatial-correlation settings.

    An absent ``correlation_matrix`` block means the defaults, enabled.

    Args:
        visualization_config: The ``plots.training`` block, or ``None`` when absent.

    Returns:
        The settings, or ``None`` when the correlation maps are off.
    """
    if visualization_config is None or not visualization_config.enabled:
        return None
    raw = visualization_config.correlation_matrix
    if raw is None:
        return PlotCorrelationMatrixConfig()
    if not raw.enabled:
        return None
    return raw


def channel_spatial_fields_for_correlation(
    pred_data: np.ndarray,
    target_data: np.ndarray,
    *,
    channel_indices: list[int],
    offset: np.ndarray | float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """
    Offset the fields and select the configured lattice directions.

    Args:
        pred_data: Predicted field, channel axis first.
        target_data: Target field, the shape of ``pred_data``.
        channel_indices: The lattice directions to keep, by channel index.
        offset: Offset subtracted from both fields (see :func:`apply_plot_offset`).

    Returns:
        The prediction, the target and their difference, each ``(K, H, W)``, and the
        channel indices.

    Raises:
        ValueError: If a field is not 2-D, channel first, after the non-spatial axes are
            flattened.
    """
    pred = flatten_non_spatial_axes(np.asarray(pred_data))
    target = flatten_non_spatial_axes(np.asarray(target_data))
    if pred.ndim != 3 or target.ndim != 3:
        raise ValueError(
            "Correlation maps require 2-D fields (C, H, W); "
            f"got pred {pred.shape}, target {target.shape}"
        )
    n_spatial = max(0, pred.ndim - 1)
    pred = apply_plot_offset(pred, offset, n_spatial_dims=n_spatial)
    target = apply_plot_offset(target, offset, n_spatial_dims=n_spatial)

    indices = list(channel_indices)
    pred_ch = pred[indices]
    target_ch = target[indices]
    error_ch = pred_ch - target_ch
    return pred_ch, target_ch, error_ch, indices


def resolve_channel_direction_labels(
    model: PlotModel,
    channel_indices: list[int],
) -> list[str]:
    """
    Return the labels of the configured lattice directions.

    Args:
        model: The model whose lattice names the directions.
        channel_indices: The lattice directions, by channel index.

    Returns:
        One label for each index.
    """
    return lattice_of(model).direction_labels(list(channel_indices))


def log_training_correlation_matrices(
    *,
    field_pairs: dict[str, tuple[np.ndarray, np.ndarray]],
    variables: list[str],
    visualization_config: PlotTrainingConfig,
    correlation_config: PlotCorrelationMatrixConfig,
    model: PlotModel,
    backend: Backend,
    plot_dir: str | Path,
    global_step: int,
    logger: NeurdeProcessLog | LoggerClass,
) -> None:
    """
    Log the cross-direction correlation map grids of the prediction and the error.

    With ``log_target`` the target gets a grid too. Each map is drawn with x horizontal
    and y up. As for the snapshots, the backend renders a figure once. With
    ``save_disk`` it goes to ``<plot_dir>/training/``. With ``log_tracker`` it goes from
    memory to the tracker. The function returns at once if fewer than two channels are
    configured or no output is on.

    Args:
        field_pairs: Physical ``(C, nx, ny)`` prediction and target arrays by variable.
        variables: Field keys to plot.
        visualization_config: The ``plots.training`` block.
        correlation_config: The ``correlation_matrix`` settings.
        model: The model whose lattice names the directions.
        backend: The backend that draws and saves the figures.
        plot_dir: Root directory of the figures.
        global_step: Optimizer step, in the file names and as the tracker step.
        logger: The process logger. Only a ``LoggerClass`` receives figures.
    """
    channel_indices = visualization_config.channel_indices
    if not channel_indices or len(channel_indices) < 2:
        return

    save_disk = visualization_config.save_disk
    log_tracker = visualization_config.log_tracker
    if not (save_disk or log_tracker):
        return
    method = correlation_config.method
    out_root = ensure_dir(Path(plot_dir) / "training")
    step_tag = f"{global_step:06d}"

    with backend.session():
        for variable in variables:
            if variable not in field_pairs:
                continue
            pred_arr, target_arr = field_pairs[variable]
            style = get_plot_style(variable, model)
            try:
                pred_ch, target_ch, error_ch, _ = (
                    channel_spatial_fields_for_correlation(
                        pred_arr,
                        target_arr,
                        channel_indices=list(channel_indices),
                        offset=style.offset,
                    )
                )
            except (IndexError, ValueError):
                continue

            direction_labels = resolve_channel_direction_labels(
                model, list(channel_indices)
            )
            field_sets = {
                "pred": (pred_ch, PREDICTION.label),
                "error": (error_ch, "Error"),
            }
            if correlation_config.log_target:
                field_sets["target"] = (target_ch, TARGET.label)

            for kind, (fields, subtitle) in field_sets.items():
                pairs = spatial_correlation_matrix(
                    np.swapaxes(fields, 1, 2), method=method
                )
                figure = backend.render(
                    correlation_figure(
                        pairs,
                        channel_labels=direction_labels,
                        title=f"{variable} {subtitle} cross-direction correlation",
                        method=method,
                    )
                )
                try:
                    if save_disk:
                        backend.save(
                            figure,
                            backend.output.path(
                                out_root, f"corr_{variable}_{kind}_step-{step_tag}"
                            ),
                        )
                    if log_tracker and isinstance(logger, LoggerClass):
                        logger.log_figure(
                            figure,
                            key=f"{correlation_config.tracker_prefix}/{variable}/{kind}",
                            step=global_step,
                        )
                finally:
                    backend.close(figure)
