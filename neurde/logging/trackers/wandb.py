# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Log metrics, figures, tables and config of a run to Weights & Biases.

:class:`WandbTracker` is the W&B backend of :class:`ExperimentTracker`. The function
:func:`get_tracker` and the training logger import this file. Each backend has its own
file, so that a missing package breaks only its own backend. The module imports
``wandb`` inside the constructor and :meth:`WandbTracker.from_active_run`. Importing the
module does not load wandb.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from omegaconf import DictConfig, OmegaConf

from neurde.config.plain import to_plain_dict
from neurde.logging.stdio import NeurdeProcessLog

from .base import (
    ExperimentTracker,
    TableCell,
    is_matplotlib_figure,
    is_plotly_figure,
)

if TYPE_CHECKING:
    from types import ModuleType

    import matplotlib.figure
    import plotly.graph_objects
    from PIL import Image
    from wandb.sdk.wandb_run import Run

log = NeurdeProcessLog(__name__)


def _append_tags(tags: list[str], values: str | Iterable[object] | None) -> None:
    if values is None:
        return
    if isinstance(values, str):
        tags.append(values)
        return
    tags.extend(str(tag) for tag in values)


class WandbTracker(ExperimentTracker):
    """
    The experiment tracker that logs to Weights & Biases.

    Scalar metrics use the step of W&B as the x-axis, or a custom ``epoch`` axis. The
    config of the run goes to ``wandb.config``. Matplotlib figures go in as images.
    Plotly figures go in as interactive plots or static images.

    Use :meth:`from_active_run` if ``wandb.init`` already ran elsewhere, for example in
    ``LoggerClass`` or in a W&B sweep agent.

    The constructor starts the run with ``wandb.init``. The tags are the configured
    tags, the ``run_tag`` and the ``tags`` of ``extra_init_kwargs``, without duplicates.
    A ``group`` in ``extra_init_kwargs`` is used if the setting is missing, and the
    setting wins when both are given. A ``settings`` entry of ``extra_init_kwargs`` is
    dropped, and ``wandb.Settings(init_timeout=120)`` replaces it.

    Args:
        cfg: The full Hydra config, which the run logs as its config.
        logging_cfg: The ``logging`` block. Its ``tracker`` entry holds
            ``interactive_plots``, ``project``, ``entity``, ``run_name``, ``group``,
            ``run_tag``, ``tags`` and ``extra_init_kwargs``.

    Raises:
        ImportError: If wandb is not installed.
    """

    def __init__(self, cfg: DictConfig, logging_cfg: DictConfig) -> None:
        import wandb  # Raises ImportError if not installed

        tracker_cfg = getattr(logging_cfg, "tracker", {})
        interactive_plots = bool(tracker_cfg.get("interactive_plots", False))
        super().__init__(interactive_plots=interactive_plots)

        project = tracker_cfg.get("project", None)
        entity = tracker_cfg.get("entity", None)
        run_name = tracker_cfg.get("run_name", None)
        group = tracker_cfg.get("group", None)
        run_tag = tracker_cfg.get("run_tag", None)
        raw_extra = tracker_cfg.get("extra_init_kwargs", {}) or {}
        if OmegaConf.is_config(raw_extra):
            extra_kwargs = to_plain_dict(raw_extra)
        else:
            extra_kwargs = dict(raw_extra)
        extra_group = extra_kwargs.pop("group", None)
        group = group if group is not None else extra_group
        configured_tags = tracker_cfg.get("tags", None)
        extra_tags = extra_kwargs.pop("tags", None)

        # Flatten the Hydra config into a plain dict for logging
        config_dict = to_plain_dict(cfg)

        tags = []
        _append_tags(tags, configured_tags)
        _append_tags(tags, run_tag)
        _append_tags(tags, extra_tags)
        tags = list(dict.fromkeys(tags))

        init_kwargs = dict(extra_kwargs)
        # Drop OmegaConf-serialized settings stubs; always use a real Settings.
        init_kwargs.pop("settings", None)
        if hasattr(wandb, "Settings"):
            init_kwargs["settings"] = wandb.Settings(init_timeout=120)

        run = wandb.init(
            project=project,
            entity=entity,
            name=run_name,
            config=config_dict,
            group=group,
            tags=tags if tags else None,
            **init_kwargs,
        )
        self._bind_wandb_run(wandb, run)

        log.info(
            f"Initialized Weights & Biases run: project={project}, "
            f"entity={entity}, name={run_name}, tags={tags}"
        )

    def _bind_wandb_run(self, wandb_module: ModuleType, run: Run) -> None:
        """Attach logging state to an existing W&B run object."""
        self._wandb = wandb_module
        self._run = run
        # Step-primary: all scalars share W&B's native ``step`` (``wandb.log(..., step=)``).
        # ``train/samples_seen`` is an optional alternate x-axis for cross-run comparisons.
        self._defined_for_step: set[tuple[str, str]] = set()
        self._run.define_metric("train/samples_seen")
        for key in ("train/loss", "train/grad_norm"):
            self._run.define_metric(key, step_metric="train/samples_seen")

    @classmethod
    def from_active_run(cls, interactive_plots: bool = False) -> WandbTracker:
        """
        Build a tracker around ``wandb.run``, which must exist.

        Args:
            interactive_plots: If True, log plotly figures as interactive plots.

        Returns:
            A tracker bound to the active run.

        Raises:
            RuntimeError: If there is no active run.
        """
        import wandb

        if wandb.run is None:
            raise RuntimeError(
                "WandbTracker.from_active_run requires an active run; "
                "call wandb.init first or use the standard WandbTracker(cfg, logging_cfg)."
            )
        instance = object.__new__(cls)
        ExperimentTracker.__init__(instance, interactive_plots=interactive_plots)
        instance._bind_wandb_run(wandb, wandb.run)
        return instance

    def log_metrics(
        self,
        metrics: dict[str, Any],
        step: int | None = None,
        step_metric: str | None = None,
    ) -> None:
        """
        Log scalar metrics to W&B.

        ``step_metric="batch"`` and ``None`` use the global step of W&B.
        ``step_metric="epoch"`` is only for custom W&B x-axes, and training does not use
        it. A step below the current step of the run is skipped.

        Args:
            metrics: The metric values by name.
            step: The step of the metrics. ``None`` lets W&B count.
            step_metric: The time scale: ``batch``, ``epoch`` or ``None``. ``epoch``
                plots each metric against the ``epoch`` key.
        """
        if step_metric == "epoch":
            to_log = dict(metrics)
            for key in to_log:
                if key == "epoch":
                    continue
                tag = (key, step_metric)
                if tag not in self._defined_for_step:
                    self._run.define_metric(key, step_metric=step_metric)
                    self._defined_for_step.add(tag)
            self._wandb.log(to_log)
            return

        to_log = dict(metrics)
        if step is not None:
            run_step = int(getattr(self._run, "step", 0) or 0)
            if run_step > 0 and step < run_step:
                log.debug(
                    "Skipping W&B log at step %s (run already at step %s)",
                    step,
                    run_step,
                )
                return
            self._wandb.log(to_log, step=step)
        else:
            self._wandb.log(to_log)

    def log_run_scalars(self, metrics: dict[str, Any]) -> None:
        """
        Write run-level scalars to ``run.summary``, off the step timeline.

        Args:
            metrics: The scalar values by name. Each is stored as a float.
        """
        if self._run is None or not metrics:
            return
        self._run.summary.update({key: float(value) for key, value in metrics.items()})

    def log_run_config(self, values: Mapping[str, float | int | str]) -> None:
        """
        Add ``values`` to ``run.config``.

        A key that is set again, on a resume, replaces its old value.

        Args:
            values: The facts by name.
        """
        if self._run is None or not values:
            return
        self._run.config.update(dict(values), allow_val_change=True)

    def log_figure(
        self,
        figure: matplotlib.figure.Figure | plotly.graph_objects.Figure | Image.Image,
        key: str,
        step: int | None = None,
        step_metric: str | None = None,
    ) -> None:
        """
        Log a figure to W&B.

        A matplotlib figure goes in as ``wandb.Image``. A plotly figure goes in as
        ``wandb.Plotly`` when ``interactive_plots`` is True and as ``wandb.Image``
        otherwise. Any other figure goes in as ``wandb.Image``. With
        ``step_metric="epoch"`` and a step, the step goes in under the key ``epoch`` and
        the figure plots against it. In every other case the figure logs at ``step``.

        Args:
            figure: The figure to log.
            key: The name of the figure.
            step: The step of the figure.
            step_metric: The time scale of the step: ``batch``, ``epoch`` or ``None``.
        """
        to_log: dict[str, Any] = {}

        if is_plotly_figure(figure):
            if self.interactive_plots:
                # Interactive plotly chart
                to_log[key] = self._wandb.Plotly(figure)
            else:
                # Static image from plotly
                to_log[key] = self._wandb.Image(figure)
        elif is_matplotlib_figure(figure):
            # W&B handles matplotlib figures automatically via wandb.Image
            to_log[key] = self._wandb.Image(figure)
        else:
            # Assume PIL Image or compatible
            to_log[key] = self._wandb.Image(figure)

        # Handle step metric association
        if step_metric in ("batch", "epoch") and step is not None:
            if step_metric == "batch":
                self._wandb.log(to_log, step=step)
                return
            to_log[step_metric] = step
            tag = (key, step_metric)
            if tag not in self._defined_for_step:
                self._run.define_metric(key, step_metric=step_metric)
                self._defined_for_step.add(tag)
            self._wandb.log(to_log)
        else:
            self._wandb.log(to_log, step=step)

    def log_table(
        self,
        key: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[TableCell]],
    ) -> None:
        """
        Log a table as a W&B ``Table`` at the next step.

        A ``None`` cell is empty.

        Args:
            key: The name of the table.
            columns: The column names.
            rows: The cells of the table.
        """
        table = self._wandb.Table(
            columns=list(columns), data=[list(row) for row in rows]
        )
        self._wandb.log({key: table})

    def finish(self) -> None:
        """Finish the W&B run and upload the remaining data."""
        if self._run is not None:
            self._run.finish()

    def get_run_id(self) -> str | None:
        """
        Return the id of the current W&B run.

        Returns:
            The run id, or ``None`` if there is no run.
        """
        if self._run is None:
            return None
        return getattr(self._run, "id", None)
