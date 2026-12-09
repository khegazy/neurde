# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Log a training run to a file, the console and an experiment tracker.

:class:`LoggerClass` composes the file log of the run, the master-only console output
and the tracker of one training run. ``neurde.training`` and ``neurde.apps.train`` import
it. This file is separate from ``neurde.logging.trackers``. The trackers know only their
backend, while this class also knows the process rank, the run tags and the file path.
It is separate from ``stdio`` because it imports the trackers, and they import
``stdio``.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Unpack

from torch import Tensor

from neurde.config.components.launch import TrackerConfig
from neurde.config.components.training import ComponentTrainConfig
from neurde.config.plain import to_plain_value
from neurde.logging.console_color import apply_neurde_stdout_format
from neurde.logging.log_tags import LogTag
from neurde.logging.stdio import WORKER_RANK_MIN_LEVEL, LogKwargs, NeurdeProcessLog
from neurde.logging.trackers.base import ExperimentTracker, NullTracker
from neurde.logging.trackers.factory import tracker_from_config
from neurde.logging.trackers.wandb import WandbTracker
from neurde.runtime.distributed.process import ProcessConfig
from neurde.utils.fs import PathLike, as_path, ensure_dir, resolve_user_path
from neurde.utils.scalar import as_float

if TYPE_CHECKING:
    from neurde.logging.trackers.base import TrackedFigure

TRAINING_LOGGER_NAME = "neurde.train"

_CONSOLE_STEP_KEYS = (
    "train/loss",
    "valid/loss",
    "train/grad_norm",
    "learning_rate",
)

_CONSOLE_FLOP_KEYS = (
    "flops/cumulative_forward",
    "flops/cumulative_backward",
    "flops/cumulative_train_step",
)


def _coerce_train_log_message(message: str) -> str:
    """Prefix training stdio with ``[train]`` for semantic console coloring."""
    if message.startswith("["):
        return message
    return f"{LogTag.TRAIN} {message}"


def _format_training_step_console(global_step: int, metrics: dict[str, float]) -> str:
    lines = [f"{LogTag.TRAIN} Step {global_step}"]
    shown: set[str] = set()

    for key in _CONSOLE_STEP_KEYS:
        if key in metrics:
            lines.append(f"  {key}: {metrics[key]:.3e}")
            shown.add(key)

    for key in _CONSOLE_FLOP_KEYS:
        if key in metrics:
            lines.append(f"  {key}: {metrics[key]:.3e}")
            shown.add(key)

    for key in sorted(metrics):
        if key in shown or key.startswith("flops/"):
            continue
        lines.append(f"  {key}: {metrics[key]:.3e}")

    return "\n".join(lines)


_WANDB_TAG_MAX_LEN = 64


def _trim_wandb_tag(tag: str, max_len: int = _WANDB_TAG_MAX_LEN) -> str | None:
    s = tag.strip()
    if not s:
        return None
    if len(s) <= max_len:
        return s
    return s[: max_len - 3] + "..."


def _training_log_formatter() -> logging.Formatter:
    return logging.Formatter(
        "[%(asctime)s][%(name)s][%(levelname)s] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _configure_training_logger(log_path: PathLike) -> logging.Logger:
    """
    Attach a file handler to the ``neurde.train`` logger and set up the console.

    The console output comes from the root logger, which Hydra or the stdio bootstrap
    configures. The training logger gets no stream handler of its own. Such a handler
    duplicated every line on stdout: the bare message and the Hydra-formatted record
    that propagates.

    Args:
        log_path: The log file. A handler for the same path is not added twice.

    Returns:
        The configured ``neurde.train`` logger.
    """
    train_log = logging.getLogger(TRAINING_LOGGER_NAME)
    train_log.setLevel(logging.INFO)
    train_log.propagate = True

    resolved = resolve_user_path(log_path)
    has_file = any(
        isinstance(h, logging.FileHandler)
        and resolve_user_path(h.baseFilename) == resolved
        for h in train_log.handlers
    )
    if not has_file:
        file_handler = logging.FileHandler(resolved, encoding="utf-8")
        file_handler.setFormatter(_training_log_formatter())
        train_log.addHandler(file_handler)

    for handler in list(train_log.handlers):
        if isinstance(handler, logging.StreamHandler) and not isinstance(
            handler, logging.FileHandler
        ):
            train_log.removeHandler(handler)

    root = logging.getLogger()
    if not any(isinstance(h, logging.StreamHandler) for h in root.handlers):
        NeurdeProcessLog.ensure_root_stdio()
    else:
        apply_neurde_stdout_format()

    return train_log


def _sanitize_tracker_tags(tags: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for t in tags:
        trimmed = _trim_wandb_tag(t)
        if trimmed is None or trimmed in seen:
            continue
        seen.add(trimmed)
        out.append(trimmed)
    return out


def _model_arch_tag(model_config: Mapping[str, Any]) -> str | None:
    """The trained model's architecture tag, from its config's ``type``."""
    arch = model_config.get("type")
    if arch is None:
        return None
    return f"model_arch-{arch}"


def _training_tracker_tags(
    *,
    case_id: str,
    experiment: str | None,
    model_type: str,
    model_config: Mapping[str, Any],
    train_config: ComponentTrainConfig | None,
    model_label: str | None,
    train_label: str | None,
    explicit_tags: list[str],
) -> list[str]:
    tags = [case_id, experiment or case_id, model_type]
    arch = _model_arch_tag(model_config)
    if arch is not None:
        tags.append(arch)
    if model_label is not None:
        tags.append(model_label)
    if train_label is not None:
        label = train_label
        if "_seed" in train_label:
            label = train_label[: train_label.find("_seed")]
        tags.append(f"train-{label}")

    train_plain = to_plain_value(train_config) if train_config is not None else None
    if isinstance(train_plain, dict):
        tags.append("training")
        for name in (train_plain.get("loss") or {}).keys():
            if name not in tags:
                tags.append(name)
        optimizer_cfg = train_plain.get("optimizer") or {}
        if isinstance(optimizer_cfg, dict) and "type" in optimizer_cfg:
            tags.append(optimizer_cfg["type"])
        scheduler_cfg = train_plain.get("scheduler")
        if isinstance(scheduler_cfg, dict) and "type" in scheduler_cfg:
            tags.append(scheduler_cfg["type"])

    tags.extend(explicit_tags)
    return _sanitize_tracker_tags(tags)


def _training_tracker_group(
    *,
    case_id: str,
    experiment: str | None,
    train_config: ComponentTrainConfig | None,
    explicit_group: str | None,
) -> str:
    if explicit_group:
        return explicit_group
    if train_config is None or experiment is None:
        return case_id
    return f"{case_id}_{experiment}"


class LoggerClass:
    """
    The training logger: the file log, the console log and the tracker of one run.

    Only the master rank logs and tracks. On any other rank every method does nothing,
    except ``error`` and ``critical``, which print to the console without the file log.
    The instance has no ``tag``, ``filename``, ``file_path``, ``logger`` or
    ``chkpt_dir``. The master rank needs at least one of ``tag``, ``model_label`` and
    ``train_label``.

    Args:
        case_id: The id of the case. It is the first tracker tag and part of the default
            tracker group.
        model_type: The name of the model type. It is a tracker tag and part of the
            default run name ``<model_type>_<tag>``.
        tracker: The tracker settings. A disabled tracker or backend ``none`` gives a
            :class:`NullTracker`.
        model_config: The config of the model. Its ``type`` gives the tag
            ``model_arch-<type>``, and it goes in the config payload of the tracker.
        log_dir: The directory of the log file ``<tag>.log``.
        chkpt_dir: The checkpoint directory. W&B writes the files of its run there.
        process_config: The process layout. It sets ``is_master``.
        train_config: The training config of the component. ``None`` gives no training
            tags and the tracker group ``case_id``.
        experiment: The name of the experiment. ``None`` selects ``case_id``. It is a
            tracker tag, and with ``train_config`` it forms the group
            ``<case_id>_<experiment>``.
        population: The name of the training population. It goes in the config
            payload of the tracker.
        model_label: The label of the model. It is a tracker tag and one part of the
            tag.
        train_label: The label of the training run. It is the tracker tag
            ``train-<label>`` without a ``_seed`` suffix, and one part of the tag.
        tag: The name of the run, which names the log file and the default run name.
            ``None`` selects ``mdl-<model_label>_train-<train_label>``, or the one label
            that is set.

    Attributes:
        case_id: The id of the case.
        experiment: The name of the experiment, or ``case_id`` if none was given.
        is_master: Whether this process logs and tracks.
        tracker_backend: ``wandb``, ``mlflow`` or ``none``. A disabled tracker gives
            ``none``.
        tracking_enabled: Whether the tracker receives data. It is False off the master
            rank, for backend ``none`` and after a backend failed to start.
        tracker: The experiment tracker. It is a :class:`NullTracker` until
            :meth:`setup_tracker` builds another.
        wandb_id: The W&B run id, or ``None`` until one is known.
        mlflow_run_id: The MLflow run id, or ``None`` until one is known.
        process_log: The :class:`NeurdeProcessLog` of the run.
        tag: The name of the run.
        file_path: The path of the log file.
        logger: The ``neurde.train`` stdlib logger.
    """

    def __init__(
        self,
        *,
        case_id: str,
        model_type: str,
        tracker: TrackerConfig,
        model_config: Mapping[str, Any],
        log_dir: PathLike,
        chkpt_dir: PathLike,
        process_config: ProcessConfig,
        train_config: ComponentTrainConfig | None = None,
        experiment: str | None = None,
        population: str | None = None,
        model_label: str | None = None,
        train_label: str | None = None,
        tag: str | None = None,
    ) -> None:
        self.case_id = case_id
        self.experiment = experiment or case_id
        self.model_type = model_type
        self.population = population
        self.tracker_config = tracker
        self.model_config = model_config
        self.train_config = train_config
        self.model_label = model_label
        self.train_label = train_label
        self.is_master = process_config.is_master

        backend = tracker.backend if tracker.enabled else "none"
        if backend in (None, ""):
            backend = "none"
        self.tracker_backend = backend
        self.tracking_enabled = self.is_master and self.tracker_backend != "none"

        self.tracker: ExperimentTracker = NullTracker()
        self.wandb_id = None
        self.mlflow_run_id = None

        self.process_log = NeurdeProcessLog(TRAINING_LOGGER_NAME, process_config)

        if not self.is_master:
            return None

        self.chkpt_dir = chkpt_dir
        assert tag is not None or model_label is not None or train_label is not None
        if tag is not None:
            self.tag = tag
        else:
            if model_label is not None and train_label is not None:
                self.tag = f"mdl-{model_label}_train-{train_label}"
            elif model_label is not None:
                self.tag = model_label
            elif train_label is not None:
                self.tag = train_label

        self.filename = f"{self.tag}.log"
        self.file_path = as_path(log_dir) / self.filename
        self.logger = _configure_training_logger(self.file_path)

    def set_tracker_resume_ids(
        self, wandb_id: str | None = None, mlflow_run_id: str | None = None
    ) -> None:
        """
        Record the run ids that the trackers resume.

        The call changes nothing off the master rank.

        Args:
            wandb_id: The W&B run id to resume. ``None`` keeps the current id.
            mlflow_run_id: The MLflow run id to resume. ``None`` keeps the current id.
        """
        if not self.is_master:
            return None
        if wandb_id is not None:
            self.wandb_id = wandb_id
        if mlflow_run_id is not None:
            self.mlflow_run_id = mlflow_run_id

    def setup_tracker(self) -> ExperimentTracker | None:
        """
        Create the experiment tracker of the run.

        If the backend is W&B and ``wandb.run`` exists, the tracker wraps that run.
        Otherwise :func:`tracker_from_config` builds it with the run name, the group and
        the tags. For W&B it passes the run id, ``resume="allow"`` and the checkpoint
        directory. If no id is known, the id is a digest of the tag plus the time. A
        backend that fails to start gives a :class:`NullTracker` and turns
        ``tracking_enabled`` off.

        Returns:
            The tracker, or ``None`` off the master rank and when tracking is disabled.
        """
        if not self.is_master or not self.tracking_enabled:
            return None

        if self.tracker_backend == "wandb":
            import wandb

            if wandb.run is not None:
                try:
                    self.tracker = WandbTracker.from_active_run(
                        interactive_plots=self.tracker_config.interactive_plots
                    )
                except RuntimeError:
                    self.tracker = NullTracker()
                rid = self.tracker.get_run_id()
                if rid is not None:
                    self.wandb_id = rid
                return self.tracker

        tags = _training_tracker_tags(
            case_id=self.case_id,
            experiment=self.experiment,
            model_type=self.model_type,
            model_config=self.model_config,
            train_config=self.train_config,
            model_label=self.model_label,
            train_label=self.train_label,
            explicit_tags=list(self.tracker_config.tags),
        )
        group = _training_tracker_group(
            case_id=self.case_id,
            experiment=self.experiment,
            train_config=self.train_config,
            explicit_group=self.tracker_config.group,
        )
        run_name = self.tracker_config.run_name or f"{self.model_type}_{self.tag}"

        extra_init: dict[str, Any] = {}
        run_id = self.mlflow_run_id
        if self.tracker_backend == "wandb":
            if self.chkpt_dir is not None:
                wandb_dir = as_path(self.chkpt_dir)
            else:
                wandb_dir = as_path(".")
            ensure_dir(wandb_dir)
            if self.wandb_id is None:
                digest = hashlib.sha256(self.tag.encode()).hexdigest()
                self.wandb_id = f"{digest}_time-{time.time()}"
            extra_init = {
                "id": self.wandb_id,
                "resume": "allow",
                "dir": str(wandb_dir),
            }

        payload = {
            "case_id": self.case_id,
            "experiment": self.experiment,
            "model_type": self.model_type,
            "population": self.population,
            "model": to_plain_value(self.model_config),
            "train": to_plain_value(self.train_config),
        }
        self.tracker = tracker_from_config(
            self.tracker_config,
            is_master=True,
            config_payload=payload,
            run_id=run_id,
            run_name=run_name,
            group=group,
            tags=tags,
            run_tag=self.tag,
            extra_init_kwargs=extra_init,
            logger=self.process_log,
        )
        if isinstance(self.tracker, NullTracker):
            self.tracking_enabled = False
            return self.tracker

        new_id = self.tracker.get_run_id()
        if self.tracker_backend == "wandb" and new_id is not None:
            self.wandb_id = new_id
        if self.tracker_backend == "mlflow" and new_id is not None:
            self.mlflow_run_id = new_id
            self.logger.info(
                "MLflow tracking active (experiment=%s, run_id=%s)",
                self.tracker_config.project,
                self.mlflow_run_id,
            )
        return self.tracker

    def log_training_step(
        self,
        global_step: int,
        metrics: Mapping[str, float | Tensor],
        *,
        console_note: str | None = None,
        tracker_only: Mapping[str, float | Tensor] | None = None,
    ) -> None:
        """
        Log training metrics to the console and the tracker on the optimizer-step axis.

        The console shows ``train/loss``, ``valid/loss``, ``train/grad_norm``,
        ``learning_rate`` and the cumulative FLOP counts first. It then shows the other
        metrics, in scientific notation, without the remaining ``flops/`` keys. The
        tracker gets every metric and ``tracker_only``. A call with no metrics does
        nothing.

        Args:
            global_step: The optimizer-step count. It is the x-axis of the tracker.
            metrics: The scalars of the step by name. A tensor converts to a float.
            console_note: A line that the console shows after the metrics.
            tracker_only: Metrics that the tracker gets and the console does not, such
                as the validation of each dataset of a mixture.
        """
        if not self.is_master:
            return None
        to_log = {k: as_float(v) for k, v in metrics.items()}
        if not to_log:
            return None
        message = _format_training_step_console(global_step, to_log)
        if console_note:
            message += f"\n  {console_note}"
        self.logger.info(message)
        if not self.tracking_enabled:
            return None
        to_log.update({k: as_float(v) for k, v in (tracker_only or {}).items()})
        self.tracker.log_metrics(to_log, step=global_step)

    def log_tracker_config(self, values: Mapping[str, float | int | str]) -> None:
        """
        Record constants of the run in the config of the tracker.

        An example is the parameter count of the model.

        Args:
            values: The constants by name.
        """
        if not self.is_master or not self.tracking_enabled:
            return None
        self.tracker.log_run_config(values)

    def log_figure(
        self,
        figure: TrackedFigure,
        key: str,
        step: int | None = None,
        step_metric: str | None = None,
    ) -> None:
        """
        Log a figure to the tracker.

        Args:
            figure: The figure: matplotlib, plotly or PIL.
            key: The name of the figure in the tracker.
            step: The step of the figure. ``None`` leaves the step to the backend.
            step_metric: The time scale of the step: ``batch`` or ``epoch``.
        """
        if not self.is_master:
            return None
        self.tracker.log_figure(figure, key, step=step, step_metric=step_metric)

    def finish_tracking(self) -> None:
        """End the run of the tracker."""
        if not self.is_master:
            return None
        self.tracker.finish()

    def _emit_train_log(
        self, level: str, message: object, *args: object, **kwargs: Unpack[LogKwargs]
    ) -> None:
        levelno = logging.getLevelNamesMapping()[level.upper()]
        if not self.is_master and levelno < WORKER_RANK_MIN_LEVEL:
            return None
        if isinstance(message, str) and not message.startswith("["):
            message = _coerce_train_log_message(message)
        if self.is_master:
            getattr(self.logger, level)(message, *args, **kwargs)
        else:
            logging.getLogger(TRAINING_LOGGER_NAME).log(
                levelno, message, *args, **kwargs
            )

    def info(self, message: object, *args: object, **kwargs: Unpack[LogKwargs]) -> None:
        """
        Log a message at INFO to the training logger.

        A string that does not start with ``[`` gets the prefix ``[train]``.

        Args:
            message: The message, with ``%`` placeholders for ``args``.
            *args: The values of the placeholders.
            **kwargs: The stdlib keywords of :class:`LogKwargs`.
        """
        self._emit_train_log("info", message, *args, **kwargs)

    def debug(
        self, message: object, *args: object, **kwargs: Unpack[LogKwargs]
    ) -> None:
        """
        Log a message at DEBUG to the training logger.

        A string that does not start with ``[`` gets the prefix ``[train]``.

        Args:
            message: The message, with ``%`` placeholders for ``args``.
            *args: The values of the placeholders.
            **kwargs: The stdlib keywords of :class:`LogKwargs`.
        """
        self._emit_train_log("debug", message, *args, **kwargs)

    def warning(
        self, message: object, *args: object, **kwargs: Unpack[LogKwargs]
    ) -> None:
        """
        Log a message at WARNING to the training logger.

        A string that does not start with ``[`` gets the prefix ``[train]``.

        Args:
            message: The message, with ``%`` placeholders for ``args``.
            *args: The values of the placeholders.
            **kwargs: The stdlib keywords of :class:`LogKwargs`.
        """
        self._emit_train_log("warning", message, *args, **kwargs)

    def error(
        self, message: object, *args: object, **kwargs: Unpack[LogKwargs]
    ) -> None:
        """
        Log a message at ERROR to the training logger.

        A string that does not start with ``[`` gets the prefix ``[train]``.

        Args:
            message: The message, with ``%`` placeholders for ``args``.
            *args: The values of the placeholders.
            **kwargs: The stdlib keywords of :class:`LogKwargs`.
        """
        self._emit_train_log("error", message, *args, **kwargs)

    def critical(
        self, message: object, *args: object, **kwargs: Unpack[LogKwargs]
    ) -> None:
        """
        Log a message at CRITICAL to the training logger.

        A string that does not start with ``[`` gets the prefix ``[train]``.

        Args:
            message: The message, with ``%`` placeholders for ``args``.
            *args: The values of the placeholders.
            **kwargs: The stdlib keywords of :class:`LogKwargs`.
        """
        self._emit_train_log("critical", message, *args, **kwargs)


def resolve_process_log(logger: NeurdeProcessLog | LoggerClass) -> NeurdeProcessLog:
    """
    Return the process log for dataset, solver and other cross-cutting messages.

    Args:
        logger: A :class:`NeurdeProcessLog`, or a :class:`LoggerClass` that holds one as
            ``process_log``.

    Returns:
        The ``process_log`` of a :class:`LoggerClass`. A :class:`NeurdeProcessLog` is
        returned as it is, which is the case in tests and in minimal train paths.
    """
    return logger if isinstance(logger, NeurdeProcessLog) else logger.process_log
