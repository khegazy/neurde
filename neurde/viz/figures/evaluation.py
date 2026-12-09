# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The comparison and forecast figures of an evaluation, and the style they use.

The comparison figure shows a prediction beside its target. The forecast figures show a
rollout of predictions at chosen horizons.

The builders in ``build/`` take plain arrays and know no model. This file reads the
reference state of the model for the offset and label. ``eval_context.py``,
``training.py`` and ``neurde.training.snapshots`` import it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from neurde.io.rollout.forecast_arrays import ForecastSeries
from neurde.simulation.access import lattice_of, solver_of
from neurde.utils.fs import PathLike, as_path, ensure_dir
from neurde.utils.scalar import as_float_or_none
from neurde.utils.tensor import tensor_to_numpy
from neurde.viz.figures.backends.base import Backend, save_figure
from neurde.viz.figures.build.comparison import ComparisonOptions, comparison_figure
from neurde.viz.figures.scale import is_signed

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.solver.base import BaseSolver
    from neurde.solver.lbm.solver import LBMSolver
    from neurde.viz.figures.spec import FigureSpec

type PlotModel = DistributedNeurdeModel | LBMSolver


@dataclass(frozen=True)
class PlotStyle:
    """
    The offset, label and colour-scale meaning of a plotted variable.

    ``symmetric`` is the meaning of the plotted quantity for the colour scale. ``True``
    is signed (a perturbation, velocity), ``False`` is positive and ``None`` is unknown.

    Args:
        offset: Value subtracted from the data, a scalar or one value for each channel.
            ``None`` subtracts nothing.
        label: Text that names the plotted quantity.
        symmetric: The meaning of the quantity for the colour scale.
    """

    offset: np.ndarray | float | None
    label: str
    symmetric: bool | None


def get_reference_plot_state(
    model: PlotModel,
) -> dict[str, float | None]:
    """
    Return the scalar reference values that perturbation plots subtract.

    A solver holds the typed parameters of the physics. Their reference state names the
    offsets. A component holds the live, name-keyed view of the same parameters. It
    resolves a reference leaf by name when the physics declares one. The function reads the
    solver of a wrapped model.

    Args:
        model: The solver, or a component, whose reference state names the offsets. A
            wrapped solver stands for its solver.

    Returns:
        The ``density`` and the ``fluid_sound_speed``, each ``None`` where the model has
        no value.

    Raises:
        TypeError: If the solver or component has no reference state.
    """
    from neurde.equilibrium_closures.base_equilibrium import BaseEquilibrium
    from neurde.solver.base import KineticSolver
    from neurde.solver.lbm.collisions.common.base_stabilizer import BaseStabilizer

    core = solver_of(model)
    if isinstance(core, KineticSolver):
        reference = core.physics.physics_parameters.reference.as_mapping()
        parameters = core.physics.physics_parameters.as_mapping()
    elif isinstance(core, (BaseEquilibrium, BaseStabilizer)):
        reference = {}
        parameters = core.physics_parameters
    else:
        raise TypeError(f"{type(core).__name__} has no reference state to plot")
    return {
        "density": as_float_or_none(
            reference.get("density", parameters.get("density"))
        ),
        "fluid_sound_speed": as_float_or_none(
            reference.get("fluid_sound_speed", parameters.get("fluid_sound_speed"))
        ),
    }


def get_plot_style(label: str, model: PlotModel) -> PlotStyle:
    """
    Return the plotting style of a variable.

    The offsets come from the configured reference state of the model, so plots show
    perturbations when that interpretation is available. A quantity with an offset
    subtracted is signed. Any other quantity is as
    :data:`~neurde.viz.figures.scale.FIELD_MEANING` says.

    Args:
        label: Name of the variable, such as ``density``, ``pressure``, ``Feq`` or
            ``F``.
        model: The model whose reference state sets the offset.

    Returns:
        The offset, the label and the meaning of the variable.
    """
    reference_state = get_reference_plot_state(model)
    lattice = lattice_of(model)
    density0 = reference_state["density"]
    fluid_sound_speed = reference_state["fluid_sound_speed"]

    if label == "density" and density0 is not None:
        return PlotStyle(offset=density0, label="density'", symmetric=True)

    if label == "pressure" and density0 is not None and fluid_sound_speed is not None:
        return PlotStyle(
            offset=fluid_sound_speed**2 * density0,
            label="pressure'",
            symmetric=True,
        )

    if label in ("Feq", "Geq") and density0 is not None:
        weights = lattice.static_weights
        offset = tensor_to_numpy(weights.squeeze() * density0)
        return PlotStyle(offset=offset, label=f"{label}'", symmetric=True)

    if label in ("F", "G") and density0 is not None:
        weights = lattice.static_weights
        offset = tensor_to_numpy(weights.squeeze() * density0)
        eq_label = f"{label}eq'"
        return PlotStyle(offset=offset, label=eq_label, symmetric=True)

    if label == "stability_scale":
        return PlotStyle(offset=None, label="α", symmetric=is_signed(label))

    return PlotStyle(offset=None, label=label, symmetric=is_signed(label))


def apply_plot_offset(
    data: np.ndarray,
    offset: np.ndarray | float | None,
    n_spatial_dims: int | None = None,
) -> np.ndarray:
    """
    Subtract an optional scalar or per-channel offset from a plot array.

    Args:
        data: Plot array, channel axis first.
        offset: A scalar, or one value for each channel. ``None`` subtracts nothing.
        n_spatial_dims: Number of spatial axes of ``data``. ``None`` takes every axis
            but the first.

    Returns:
        The data minus the offset. The data itself where ``offset`` is ``None``.
    """
    if offset is None:
        return data

    if n_spatial_dims is None:
        n_spatial_dims = max(0, len(np.shape(data)) - 1)

    offset_arr = np.asarray(offset, dtype=np.asarray(data).dtype)
    if offset_arr.ndim == 1:
        offset_arr = offset_arr.reshape(-1, *([1] * n_spatial_dims))
    return data - offset_arr


def evaluation_figure(
    *,
    pred_data: np.ndarray,
    target_data: np.ndarray,
    label: str,
    model: PlotModel,
    options: ComparisonOptions,
) -> FigureSpec:
    """
    Build the comparison figure of a prediction and its target.

    The figure follows the plot style of ``label``. Both arrays are offset by the
    reference state. The colour scale is symmetric when the style says so.

    Args:
        pred_data: Prediction, channel axis first.
        target_data: Target, the shape of ``pred_data``.
        label: Name of the plotted variable.
        model: The model whose reference state sets the offset.
        options: How the figure reads its data. ``symmetric`` is replaced by the style.

    Returns:
        The figure spec.
    """
    style = get_plot_style(label, model)
    return comparison_figure(
        [
            apply_plot_offset(pred_data, style.offset),
            apply_plot_offset(target_data, style.offset),
        ],
        style.label,
        options.model_copy(update={"symmetric": style.symmetric}),
    )


def plot_evaluation_result(
    *,
    pred_data: np.ndarray,
    target_data: np.ndarray,
    label: str,
    model: PlotModel,
    backend: Backend,
    plot_dir: PathLike,
    filename: str,
    options: ComparisonOptions,
) -> None:
    """
    Save the comparison figure of a prediction and its target.

    Args:
        pred_data: Prediction, channel axis first.
        target_data: Target, the shape of ``pred_data``.
        label: Name of the plotted variable.
        model: The model whose reference state sets the offset.
        backend: The backend that draws and saves the figure.
        plot_dir: Directory of the file.
        filename: File name without the suffix. The backend adds its format.
        options: How the figure reads its data.
    """
    save_figure(
        backend,
        evaluation_figure(
            pred_data=pred_data,
            target_data=target_data,
            label=label,
            model=model,
            options=options,
        ),
        backend.output.path(plot_dir, filename),
    )


def plot_forecast(
    series: Mapping[str, ForecastSeries],
    *,
    record_steps: Sequence[int],
    plot_steps: Iterable[int],
    plot_dir: PathLike,
    start_idx: int,
    model: BaseSolver | LBMSolver,
    backend: Backend,
    options: ComparisonOptions,
    heatmap: bool = False,
    line_outs: Sequence[Mapping[str, int]] | None = None,
) -> None:
    """
    Draw the forecast of each variable at each horizon.

    The function draws the prediction of each variable of ``series`` at each step of
    ``plot_steps``. It draws the target beside it where the target exists. A horizon
    with no ground truth is drawn as the lone prediction.

    The figures of a horizon go to ``plot_dir``. If the run asks for them, they go to
    its ``heatmap`` directory and to one ``line_ax<axis>_i<index>`` directory for each
    line-out.

    Args:
        series: Frames of each variable by name, one for each recorded step.
        record_steps: The steps at which the frames were recorded.
        plot_steps: The steps to draw. Each must be in ``record_steps``.
        plot_dir: Root directory of the figures.
        start_idx: Index of the step that the forecast starts from. It appears in the
            file names as ``t0-<start_idx>``.
        model: The model whose reference state sets the offsets.
        backend: The backend that draws and saves the figures.
        options: How the figures read their data.
        heatmap: Whether to write heatmap figures to the ``heatmap`` directory.
        line_outs: Line-outs, each a mapping with the keys ``axis`` and ``index``.
            ``None`` means none.

    Raises:
        ValueError: If a step of ``plot_steps`` is not in ``record_steps``. The function
            draws nothing then.
    """
    plot_dir = as_path(plot_dir)
    plot_step_set = set(plot_steps)
    unrecorded = sorted(plot_step_set - set(record_steps))
    if unrecorded:
        raise ValueError(
            f"plot_steps {unrecorded} were not recorded: record_steps is "
            f"{list(record_steps)}"
        )
    heatmap_dir = ensure_dir(plot_dir / "heatmap") if heatmap else None
    line_out_dirs = {
        (line_out["axis"], line_out["index"]): ensure_dir(
            plot_dir / f"line_ax{line_out['axis']}_i{line_out['index']}"
        )
        for line_out in line_outs or []
    }

    with backend.session():
        for variable, frames in series.items():
            style = get_plot_style(variable, model)
            style_options = options.model_copy(update={"symmetric": style.symmetric})
            for step, pred_data, target_data in zip(
                record_steps, frames.pred, frames.target, strict=True
            ):
                if step not in plot_step_set:
                    continue
                base_filename = f"forecast_{variable}_t0-{start_idx}_dt-{step}"
                panels = [apply_plot_offset(pred_data, style.offset)]
                if target_data is not None:
                    panels.append(apply_plot_offset(target_data, style.offset))

                if heatmap_dir is not None:
                    save_figure(
                        backend,
                        comparison_figure(panels, style.label, style_options),
                        backend.output.path(heatmap_dir, base_filename),
                    )
                for key, out_dir in line_out_dirs.items():
                    save_figure(
                        backend,
                        comparison_figure(
                            panels,
                            style.label,
                            style_options.model_copy(update={"line_out": key}),
                        ),
                        backend.output.path(out_dir, base_filename),
                    )
                if heatmap_dir is None and not line_out_dirs:
                    save_figure(
                        backend,
                        comparison_figure(panels, style.label, style_options),
                        backend.output.path(plot_dir, base_filename),
                    )
