# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Log metrics, figures, tables and parameters of a run to MLflow.

:class:`MlflowTracker` is the MLflow backend of :class:`ExperimentTracker`. It supports
local and remote tracking servers. Only :func:`get_tracker` imports this file, and only
for the backend ``mlflow``. The class imports ``mlflow`` in its constructor, so a run
without MLflow never loads the package.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from omegaconf import DictConfig, OmegaConf

from neurde.logging.stdio import NeurdeProcessLog
from neurde.utils.dict_utils import flatten_nested_dict

from .base import ExperimentTracker, TableCell, is_matplotlib_figure, is_plotly_figure

if TYPE_CHECKING:
    import matplotlib.figure
    import plotly.graph_objects
    from PIL import Image

log = NeurdeProcessLog(__name__)


class MlflowTracker(ExperimentTracker):
    """
    The experiment tracker that logs to MLflow.

    The tracker supports local (sqlite or file) and remote servers through
    ``tracking_uri``. If ``run_id`` is set, for example from a checkpoint on a resume,
    the tracker continues that run and does not create a new one. A new run logs the
    flattened ``cfg`` as params. A resumed run does not, so keys are not duplicated. The
    experiment name is the ``project`` setting, or ``default``.

    The constructor sets ``MLFLOW_TRACKING_INSECURE_TLS`` if ``insecure_tls`` is set,
    and ``MLFLOW_TRACKING_USERNAME`` if ``username`` is set. It reads the password from
    ``MLFLOW_TRACKING_PASSWORD`` and warns if the variable is missing.

    Args:
        cfg: The full Hydra config.
        logging_cfg: The ``logging`` block. Its ``tracker`` entry holds
            ``interactive_plots``, ``insecure_tls``, ``username``, ``tracking_uri``,
            ``project``, ``run_name``, ``run_tag`` and ``run_id``.
        run_id: The MLflow run to resume. ``None`` selects the ``run_id`` setting, and
            then a new run.

    Raises:
        ImportError: If mlflow is not installed.
    """

    def __init__(
        self,
        cfg: DictConfig,
        logging_cfg: DictConfig,
        run_id: str | None = None,
    ) -> None:
        import mlflow  # Raises ImportError if not installed

        tracker_cfg = getattr(logging_cfg, "tracker", {})
        interactive_plots = bool(tracker_cfg.get("interactive_plots", False))
        super().__init__(interactive_plots=interactive_plots)

        mlflow.enable_system_metrics_logging()

        # --- Environment Configuration ---
        # TLS verification for self-signed certs
        if tracker_cfg.get("insecure_tls", False):
            os.environ["MLFLOW_TRACKING_INSECURE_TLS"] = "true"

        # Authentication: username from config, password from environment
        username = tracker_cfg.get("username", None)
        if username:
            os.environ["MLFLOW_TRACKING_USERNAME"] = username

        if username and "MLFLOW_TRACKING_PASSWORD" not in os.environ:
            log.warning(
                "MLflow username set in config, but MLFLOW_TRACKING_PASSWORD "
                "not found in environment. Authentication may fail."
            )

        # Tracking URI
        tracking_uri = tracker_cfg.get("tracking_uri", None)
        if tracking_uri is not None:
            mlflow.set_tracking_uri(tracking_uri)
            log.info(f"MLflow tracking URI set to: {tracking_uri}")

        # --- Experiment and Run Setup ---
        project = tracker_cfg.get("project", None)
        run_name = tracker_cfg.get("run_name", None)
        run_tag = tracker_cfg.get("run_tag", None)
        resume_run_id = run_id or tracker_cfg.get("run_id", None)

        experiment_name = project or "default"
        mlflow.set_experiment(experiment_name)

        self._mlflow = mlflow
        if resume_run_id is not None:
            self._run = mlflow.start_run(run_id=resume_run_id)
            log.info(f"Resumed MLflow run: run_id={resume_run_id}")
        else:
            self._run = mlflow.start_run(run_name=run_name)

        if run_tag is not None:
            mlflow.set_tag("run_tag", str(run_tag))

        # Log full config as parameters only when starting a new run (avoid
        # duplicate keys when resuming from checkpoint).
        if resume_run_id is None:
            config_dict = OmegaConf.to_container(cfg, resolve=True)
            if isinstance(config_dict, dict):
                flat_params = flatten_nested_dict(config_dict)
                self._log_params_safe(flat_params)

        log.info(
            f"Initialized MLflow run: experiment={experiment_name}, name={run_name}, "
            f"tracking_uri={mlflow.get_tracking_uri()}"
        )

    def _log_params_safe(self, params: dict[str, Any]) -> None:
        """Log params, cutting a value over 500 characters to 497 and ``...``."""
        for k, v in params.items():
            str_v = str(v)
            # MLflow has a 500 character limit for param values
            if len(str_v) > 500:
                log.debug(f"Truncating param '{k}' (length {len(str_v)} > 500)")
                str_v = str_v[:497] + "..."
            self._mlflow.log_param(k, str_v)

    def log_metrics(
        self,
        metrics: dict[str, Any],
        step: int | None = None,
        step_metric: str | None = None,
    ) -> None:
        """
        Log scalar metrics to MLflow.

        MLflow has one step timeline, so the method ignores ``step_metric``. The caller
        passes ``step=global_step`` for batch and epoch metrics, so they share the
        timeline. A value that is not an int or a float is skipped.

        Args:
            metrics: The metric values by name.
            step: The step of the metrics. ``None`` logs without a step.
            step_metric: Ignored.
        """
        for k, v in metrics.items():
            # Skip non-numeric values
            if not isinstance(v, (int, float)):
                continue
            if step is not None:
                self._mlflow.log_metric(k, float(v), step=step)
            else:
                self._mlflow.log_metric(k, float(v))

    def log_run_scalars(self, metrics: dict[str, Any]) -> None:
        """
        Log run-level scalars as MLflow params, off the step timeline.

        A value that is not an int or a float is skipped.

        Args:
            metrics: The scalar values by name. Each is stored as ``str(float(value))``.
        """
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                self._mlflow.log_param(k, str(float(v)))

    def log_run_config(self, values: Mapping[str, float | int | str]) -> None:
        """
        Log ``values`` as MLflow params.

        Args:
            values: The facts by name.
        """
        self._log_params_safe(dict(values))

    def log_figure(
        self,
        figure: matplotlib.figure.Figure | plotly.graph_objects.Figure | Image.Image,
        key: str,
        step: int | None = None,
        step_metric: str | None = None,
    ) -> None:
        """
        Log a figure to MLflow.

        A matplotlib figure goes through ``mlflow.log_figure`` as PNG. A plotly figure
        goes through ``mlflow.log_figure`` as HTML when ``interactive_plots`` is True
        and as PNG otherwise. A PIL image goes through ``mlflow.log_image``. The
        artifact file name is ``<key>_<step>_<timestamp>`` with the extension ``.html``
        or ``.png``. The step has six digits, and a missing step is ``000000``. The
        timestamp is the Unix time in seconds.

        Args:
            figure: The figure to log.
            key: The name of the figure, the start of the artifact file name.
            step: The step of the figure.
            step_metric: Ignored.
        """
        timestamp = int(time.time())
        step_str = str(step).zfill(6) if step is not None else "000000"

        if is_plotly_figure(figure):
            if self.interactive_plots:
                # Interactive HTML
                artifact_file = f"{key}_{step_str}_{timestamp}.html"
            else:
                # Static PNG
                artifact_file = f"{key}_{step_str}_{timestamp}.png"
            self._mlflow.log_figure(figure=figure, artifact_file=artifact_file)

        elif is_matplotlib_figure(figure):
            artifact_file = f"{key}_{step_str}_{timestamp}.png"
            self._mlflow.log_figure(figure=figure, artifact_file=artifact_file)

        else:
            # PIL Image or compatible
            artifact_file = f"{key}_{step_str}_{timestamp}.png"
            self._mlflow.log_image(image=figure, artifact_file=artifact_file)

    def log_table(
        self,
        key: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[TableCell]],
    ) -> None:
        """
        Log a table as the JSON artifact ``<key>.json``.

        The artifact is ``{"columns": [...], "data": [[...], ...]}``. A ``None`` cell is
        ``null``.

        Args:
            key: The name of the table, the start of the artifact file name.
            columns: The column names.
            rows: The cells of the table. ``None`` is an empty cell.
        """
        self._mlflow.log_dict(
            {"columns": list(columns), "data": [list(row) for row in rows]},
            f"{key}.json",
        )

    def finish(self) -> None:
        """End the MLflow run."""
        self._mlflow.end_run()

    def get_run_id(self) -> str | None:
        """
        Return the id of the current MLflow run, for the resume of a checkpoint.

        Returns:
            The run id, or ``None`` if there is no run.
        """
        if self._run is not None:
            return self._run.info.run_id
        return None
