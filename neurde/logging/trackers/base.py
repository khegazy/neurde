# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the tracker interface, the tracker that disables tracking and the figure checks.

:class:`ExperimentTracker` is the interface of every backend. :class:`NullTracker` is
the tracker that disables tracking. The figure checks test the type of a figure without
importing matplotlib or plotly. Each backend module imports this file. It is a separate
file so that a caller can use a tracker without loading wandb or mlflow.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import matplotlib.figure
    import plotly.graph_objects
    from PIL import Image

    type TrackedFigure = (
        matplotlib.figure.Figure | plotly.graph_objects.Figure | Image.Image
    )

# One cell of a tracked table; ``None`` is an empty cell (a value that does not exist,
# e.g. the error against a target the dataset does not reach).
type TableCell = float | int | str | bool | None


def is_matplotlib_figure(obj: object) -> bool:
    """
    Tell whether an object is a matplotlib figure, without importing matplotlib.

    Args:
        obj: The object to test.

    Returns:
        True if the module of the type starts with ``matplotlib`` and the type is named
        ``Figure``.
    """
    return (
        type(obj).__module__.startswith("matplotlib") and type(obj).__name__ == "Figure"
    )


def is_plotly_figure(obj: object) -> bool:
    """
    Tell whether an object is a plotly figure, without importing plotly.

    Args:
        obj: The object to test.

    Returns:
        True if the module of the type starts with ``plotly`` and the name of the type
        contains ``Figure``.
    """
    return type(obj).__module__.startswith("plotly") and "Figure" in type(obj).__name__


class ExperimentTracker(ABC):
    """
    The experiment-tracking interface of every backend.

    A backend implements the abstract methods. The interface does not depend on a
    backend, so a caller logs to W&B, to MLflow or to nothing in the same way.

    Args:
        interactive_plots: If True, log plotly figures as interactive HTML where the
            backend supports it. If False, log them as static images.
    """

    def __init__(self, interactive_plots: bool = False) -> None:
        self.interactive_plots = interactive_plots

    @abstractmethod
    def log_metrics(
        self,
        metrics: dict[str, Any],
        step: int | None = None,
        step_metric: str | None = None,
    ) -> None:
        """
        Log scalar metrics.

        Args:
            metrics: The metric values by name.
            step: The step or iteration number of the metrics.
            step_metric: The time scale of the metrics: ``batch`` or ``epoch``. W&B
                plots an epoch metric against the ``epoch`` key. MLflow ignores it and
                uses ``step`` as one timeline.
        """

    @abstractmethod
    def log_figure(
        self,
        figure: TrackedFigure,
        key: str,
        step: int | None = None,
        step_metric: str | None = None,
    ) -> None:
        """
        Log a figure with the native support of the backend.

        The method handles matplotlib figures, plotly figures and PIL images. A plotly
        figure is logged as interactive HTML when ``interactive_plots`` is True.
        Otherwise it is logged as a static image.

        Args:
            figure: The figure to log.
            key: The name of the figure in the backend.
            step: The step or iteration number of the figure.
            step_metric: The time scale of the step: ``batch`` or ``epoch``.
        """

    @abstractmethod
    def log_table(
        self,
        key: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[TableCell]],
    ) -> None:
        """
        Log a table under ``key``, with one row for each entry of ``rows``.

        Args:
            key: The name of the table. A ``/`` groups tables in the UI of the backend.
            columns: The column names. Each row has as many cells as there are columns.
            rows: The cells of the table, scalars only. ``None`` is an empty cell.
        """

    def log_run_scalars(self, metrics: dict[str, Any]) -> None:
        """
        Log scalars that are constant over the run or describe the whole run.

        The scalars do not belong to a training step. This default does nothing.

        Args:
            metrics: The scalar values by name.
        """

    @abstractmethod
    def log_run_config(self, values: Mapping[str, float | int | str]) -> None:
        """
        Record facts of the run that are known once and never plotted.

        An example is the size of the model. The facts sit beside the configuration of
        the run: the ``config`` of W&B, the params of MLflow. A summary scalar
        (``log_run_scalars``) is for what the run measured. The backends chart every
        summary key, and a constant has no curve to chart.

        Args:
            values: The facts by name.
        """

    @abstractmethod
    def finish(self) -> None:
        """End the tracked run and release its resources."""

    def get_run_id(self) -> str | None:
        """
        Return the id of the current run if the backend supports resuming.

        This default returns ``None``.

        Returns:
            The run id, or ``None`` if the backend does not support it or has no run.
        """
        return None


class NullTracker(ExperimentTracker):
    """
    The tracker of a run without tracking.

    Every method does nothing, so a caller need not check for ``None``.

    Args:
        interactive_plots: The setting that the base class stores. The methods ignore
            it.
    """

    def __init__(self, interactive_plots: bool = False) -> None:
        super().__init__(interactive_plots=interactive_plots)

    def log_metrics(
        self,
        metrics: dict[str, Any],
        step: int | None = None,
        step_metric: str | None = None,
    ) -> None:
        """
        Drop the metrics.

        Args:
            metrics: The metric values by name, which the tracker ignores.
            step: The step number, which the tracker ignores.
            step_metric: The time scale, which the tracker ignores.
        """
        pass

    def log_figure(
        self,
        figure: TrackedFigure,
        key: str,
        step: int | None = None,
        step_metric: str | None = None,
    ) -> None:
        """
        Drop the figure.

        Args:
            figure: The figure, which the tracker ignores.
            key: The name of the figure, which the tracker ignores.
            step: The step number, which the tracker ignores.
            step_metric: The time scale, which the tracker ignores.
        """
        pass

    def log_table(
        self,
        key: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[TableCell]],
    ) -> None:
        """
        Drop the table.

        Args:
            key: The name of the table, which the tracker ignores.
            columns: The column names, which the tracker ignores.
            rows: The cells, which the tracker ignores.
        """
        pass

    def log_run_scalars(self, metrics: dict[str, Any]) -> None:
        """
        Drop the scalars.

        Args:
            metrics: The scalar values by name, which the tracker ignores.
        """
        pass

    def log_run_config(self, values: Mapping[str, float | int | str]) -> None:
        """
        Drop the facts.

        Args:
            values: The facts by name, which the tracker ignores.
        """
        pass

    def finish(self) -> None:
        """Do nothing."""
        pass
