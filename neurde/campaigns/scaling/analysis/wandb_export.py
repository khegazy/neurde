# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Export the metrics of scaling campaign runs from Weights & Biases.

``export_cooldown_rows`` finds the W&B run of each cooldown in a manifest and reads its
metrics at the end step of the cooldown into a ``CooldownExportRow``.

This is a separate file because it holds the optional ``wandb`` import, which
``_require_wandb`` defers to the first call. ``report.py`` and the export and verify
scripts import it. The planning code never does.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from neurde.campaigns.scaling.tracker_tags import tracker_group_from_manifest
from neurde.utils.fs import PathLike, resolve_user_path

if TYPE_CHECKING:
    from wandb.apis.public import Run

    from neurde.campaigns.scaling.manifest import (
        CampaignManifest,
        CooldownPointEntry,
        SeedRunEntry,
    )

VALID_LOSS_KEY = "valid/loss"
TRAIN_LOSS_KEY = "train/loss"
CUMULATIVE_FLOPS_KEY = "flops/cumulative_train_step"

EXPORT_METRIC_KEYS = (
    VALID_LOSS_KEY,
    TRAIN_LOSS_KEY,
    CUMULATIVE_FLOPS_KEY,
)


@dataclass
class CooldownExportRow:
    """
    The export row of one cooldown: its plan, its W&B run and its end-step metrics.

    Args:
        cooldown_id: The name of the cooldown.
        seed_id: The name of the seed run.
        width: The primary analysis width of the point.
        budget_label: The short label of the FLOP budget.
        flop_budget: The target cumulative training FLOPs of the cooldown.
        cooldown_from_step: The global step where the cooldown starts.
        cooldown_to_step: The global step where the cooldown ends.
        n_parameters_planned: The parameter count of the point. ``None`` when the
            manifest has none.
        flops_per_step_planned: The planned FLOPs of one optimizer step. ``None`` when
            the manifest has none.
        flops_projected_total: The projected cumulative FLOPs at the end. ``None`` when
            the manifest has none.
        paths_run_dir: The run directory of the cooldown.
        wandb_run_id: The id of the matched W&B run. ``None`` when no run matched.
        wandb_run_name: The name of the matched W&B run.
        wandb_run_url: The URL of the matched W&B run.
        wandb_state: The W&B state of the matched run.
        global_step: The step of the metrics that were read. ``None`` when none were
            found.
        valid_loss: The validation loss at ``global_step``.
        train_loss: The training loss at ``global_step``.
        cumulative_flops: The cumulative training FLOPs at ``global_step``.
        flop_rel_error: ``cumulative_flops / flop_budget - 1``, set when the status is
            ``ok``.
        status: ``ok``, ``missing_wandb`` (no run matched), ``metrics_missing`` or
            ``incomplete`` (the latest step is below the end step).
        status_detail: A line that explains the status.
    """

    cooldown_id: str
    seed_id: str
    width: int
    budget_label: str
    flop_budget: float
    cooldown_from_step: int
    cooldown_to_step: int
    n_parameters_planned: int | None
    flops_per_step_planned: int | None
    flops_projected_total: int | None
    paths_run_dir: str
    wandb_run_id: str | None = None
    wandb_run_name: str | None = None
    wandb_run_url: str | None = None
    wandb_state: str | None = None
    global_step: int | None = None
    valid_loss: float | None = None
    train_loss: float | None = None
    cumulative_flops: float | None = None
    flop_rel_error: float | None = None
    status: str = "missing_wandb"
    status_detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the row to a plain dictionary.

        Returns:
            The dictionary.
        """
        return asdict(self)


def _require_wandb() -> ModuleType:
    """Import wandb, or raise an ImportError that names the extra."""
    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "wandb is required for scaling export. Install with: "
            "uv sync --extra tracking"
        ) from exc
    return wandb


def default_wandb_entity() -> str | None:
    """
    Read the default W&B entity from the environment.

    Returns:
        The value of ``WANDB_ENTITY``, or ``None`` if it is unset.
    """
    return os.environ.get("WANDB_ENTITY")


def default_wandb_project() -> str:
    """
    Read the default W&B project from the environment.

    Returns:
        The value of ``WANDB_PROJECT``, or ``neurde`` if it is unset.
    """
    return os.environ.get("WANDB_PROJECT", "neurde")


def fetch_runs(
    *,
    entity: str,
    project: str,
    group: str | None = None,
    tag: str | None = None,
) -> list[Run]:
    """
    Fetch the W&B runs of a project.

    Args:
        entity: The W&B entity.
        project: The W&B project.
        group: Keep only the runs of this group. ``None`` keeps every group.
        tag: Keep only the runs that carry this tag. ``None`` keeps every run.

    Returns:
        The runs.
    """
    wandb = _require_wandb()
    api = wandb.Api()
    path = f"{entity}/{project}"
    filters: dict[str, Any] = {}
    if group:
        filters["group"] = group
    if tag:
        filters["tags"] = {"$in": [tag]}
    runs = api.runs(path, filters=filters or None)
    return list(runs)


def index_runs_by_name(runs: Iterable[Run]) -> dict[str, Run]:
    """
    Index W&B runs by name.

    A run with no name is left out. A later run replaces an earlier run of the same
    name.

    Args:
        runs: The runs.

    Returns:
        The runs, keyed by name.
    """
    out: dict[str, Run] = {}
    for run in runs:
        name = getattr(run, "name", None)
        if name:
            out[str(name)] = run
    return out


def find_local_wandb_run_json(run_root: PathLike) -> Path | None:
    """
    Locate the tracker run metadata under the run directory of a cooldown.

    The function prefers the ``tracker_run.json`` of the run directory itself. Otherwise
    it takes the newest one by modification time under ``hydra/<job>/``. The file name
    is :data:`~neurde.logging.trackers.factory.TRACKER_RUN_META_FILE`.

    Args:
        run_root: The ``paths.run_dir`` of the cooldown.

    Returns:
        The path of the file, or ``None`` if there is none.
    """
    from neurde.logging.trackers.factory import TRACKER_RUN_META_FILE

    root = resolve_user_path(run_root)
    for name in (TRACKER_RUN_META_FILE,):
        direct = root / name
        if direct.is_file():
            return direct
    hydra = root / "hydra"
    if not hydra.is_dir():
        return None
    candidates = sorted(
        (
            job / name
            for job in hydra.iterdir()
            if job.is_dir()
            for name in (TRACKER_RUN_META_FILE,)
        ),
        key=lambda path: path.stat().st_mtime if path.is_file() else 0,
        reverse=True,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_local_wandb_run_id(run_root: PathLike) -> str | None:
    """
    Read the W&B run id from the tracker run metadata of a run directory.

    Args:
        run_root: The ``paths.run_dir`` of the run.

    Returns:
        The id, or ``None`` if there is no metadata or it holds no id.
    """
    meta = find_local_wandb_run_json(run_root)
    if meta is None:
        return None
    with meta.open() as handle:
        data = json.load(handle)
    run_id = data.get("id")
    return str(run_id) if run_id else None


def fetch_run_by_id(*, entity: str, project: str, run_id: str) -> Run:
    """
    Fetch one W&B run by its id.

    Args:
        entity: The W&B entity.
        project: The W&B project.
        run_id: The W&B run id.

    Returns:
        The run.
    """
    wandb = _require_wandb()
    api = wandb.Api()
    return api.run(f"{entity}/{project}/{run_id}")


def resolve_wandb_run(
    cooldown_id: str,
    *,
    by_name: dict[str, Run],
    paths_run_dir: str | None,
    entity: str,
    project: str,
) -> tuple[Run | None, str]:
    """
    Match a manifest cooldown to a W&B run.

    The function looks in the name index first. Then it reads the run id from the local
    ``tracker_run.json`` under ``paths_run_dir`` and fetches that run.

    Args:
        cooldown_id: The name of the cooldown. It is also the run name.
        by_name: The W&B runs, keyed by name.
        paths_run_dir: The run directory of the cooldown. ``None`` skips the local
            lookup.
        entity: The W&B entity.
        project: The W&B project.

    Returns:
        The run and how it was found: ``name``, ``local_id``, ``local_id_unresolved``
        (the id exists and the lookup failed) or ``missing``. The run is ``None`` unless
        the way is ``name`` or ``local_id``.
    """
    run = by_name.get(cooldown_id)
    if run is not None:
        return run, "name"

    if paths_run_dir:
        run_id = load_local_wandb_run_id(paths_run_dir)
        if run_id:
            try:
                return fetch_run_by_id(
                    entity=entity, project=project, run_id=run_id
                ), "local_id"
            except Exception:
                return None, "local_id_unresolved"

    return None, "missing"


def _metric_value(row: dict[str, Any], key: str) -> float | None:
    """Read a metric as a float, or None if it is missing or not a number."""
    value = row.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _select_metrics_at_step(
    rows: Iterable[dict[str, Any]],
    key_list: list[str],
    target_step: int,
) -> tuple[dict[str, float], int | None]:
    """Pick exact ``target_step`` metrics, else the latest row with step <= target."""
    exact: dict[str, float] | None = None
    best_step: int | None = None
    best_row: dict[str, float] | None = None

    for row in rows:
        step_raw = row.get("_step")
        if step_raw is None:
            continue
        step = int(step_raw)
        parsed = {
            key: val for key in key_list if (val := _metric_value(row, key)) is not None
        }
        if not parsed:
            continue
        if step == int(target_step):
            exact = parsed
            break
        if step <= int(target_step) and (best_step is None or step > best_step):
            best_step = step
            best_row = parsed

    if exact is not None:
        return exact, int(target_step)
    if best_row is not None:
        return best_row, best_step
    return {}, None


def _metrics_from_summary(
    run: Run,
    key_list: list[str],
    target_step: int,
) -> tuple[dict[str, float], int | None]:
    """Use run summary when it holds the endpoint (or best available) step."""
    summary = dict(getattr(run, "summary", {}) or {})
    step_raw = summary.get("_step")
    if step_raw is None:
        return {}, None
    step = int(step_raw)
    if step > int(target_step):
        return {}, None
    parsed = {
        key: val for key in key_list if (val := _metric_value(summary, key)) is not None
    }
    if not parsed:
        return {}, None
    return parsed, step


def metrics_at_step(
    run: Run,
    target_step: int,
    keys: Iterable[str] = EXPORT_METRIC_KEYS,
) -> tuple[dict[str, float], int | None]:
    """
    Read the metrics logged at a step, or at the latest step before it.

    The function reads the run summary first, which is reliable for the final step of a
    long run. Then it reads the sampled history, and last ``scan_history``. It does not
    request ``_step`` from ``scan_history``, because wandb 0.27 and later reject it.

    Args:
        run: The W&B run.
        target_step: The global step to read.
        keys: The metric keys.

    Returns:
        The metrics found and their step. The step is ``target_step`` or the latest
        earlier step. Both are empty and ``None`` when nothing was logged.
    """
    key_list = list(keys)
    target = int(target_step)

    summary_metrics, summary_step = _metrics_from_summary(run, key_list, target)
    if summary_step == target and summary_metrics:
        return summary_metrics, summary_step

    try:
        history_rows = run.history(
            samples=min(max(target + 1, 500), 10_000),
            keys=key_list,
            pandas=False,
        )
    except Exception:
        history_rows = []
    metrics, step = _select_metrics_at_step(history_rows or [], key_list, target)
    if step is not None:
        return metrics, step

    if summary_metrics and summary_step is not None:
        return summary_metrics, summary_step

    try:
        scan_rows = run.scan_history(keys=key_list)
    except Exception:
        return {}, None
    return _select_metrics_at_step(scan_rows, key_list, target)


def build_cooldown_export_row(
    entry: CooldownPointEntry,
    *,
    run: Run | None,
    seeds: dict[str, SeedRunEntry],
) -> CooldownExportRow:
    """
    Build the export row of one cooldown.

    Args:
        entry: The cooldown entry of the manifest.
        run: The matched W&B run. ``None`` when no run matched.
        seeds: The seed run entries of the manifest, keyed by seed id.

    Returns:
        The row.
    """
    seed = seeds.get(entry.seed_id)
    target_step = entry.cooldown_to_step
    flop_budget = entry.flop_budget

    row = CooldownExportRow(
        cooldown_id=entry.cooldown_id,
        seed_id=entry.seed_id,
        width=entry.width,
        budget_label=entry.budget_label,
        flop_budget=flop_budget,
        cooldown_from_step=entry.cooldown_from_step,
        cooldown_to_step=target_step,
        n_parameters_planned=seed.n_parameters if seed and seed.n_parameters else None,
        flops_per_step_planned=entry.flops_per_step or None,
        flops_projected_total=entry.flops_projected_total or None,
        paths_run_dir=entry.paths_run_dir,
    )

    if run is None:
        row.status = "missing_wandb"
        row.status_detail = "no W&B run matched run_name or local tracker_run.json"
        return row

    row.wandb_run_id = str(run.id)
    row.wandb_run_name = str(run.name)
    row.wandb_run_url = str(getattr(run, "url", ""))
    row.wandb_state = str(getattr(run, "state", None))

    metrics, step = metrics_at_step(run, target_step)
    row.global_step = step
    row.valid_loss = metrics.get(VALID_LOSS_KEY)
    row.train_loss = metrics.get(TRAIN_LOSS_KEY)
    row.cumulative_flops = metrics.get(CUMULATIVE_FLOPS_KEY)

    if step is None:
        row.status = "metrics_missing"
        row.status_detail = f"no tracker history at step {target_step}"
        return row

    if step < target_step:
        row.status = "incomplete"
        row.status_detail = f"latest step {step} < target {target_step}"
    elif row.valid_loss is None:
        row.status = "metrics_missing"
        row.status_detail = f"missing {VALID_LOSS_KEY} at step {step}"
    elif row.cumulative_flops is None:
        row.status = "metrics_missing"
        row.status_detail = f"missing {CUMULATIVE_FLOPS_KEY} at step {step}"
    else:
        row.status = "ok"
        if flop_budget > 0:
            row.flop_rel_error = row.cumulative_flops / flop_budget - 1.0

    return row


@dataclass
class WandbExportMeta:
    """
    What an export fetched.

    Args:
        entity: The W&B entity.
        project: The W&B project.
        group: The W&B group that was queried.
        scaling_tag: The tag that filtered the runs. ``None`` when none did.
        runs_fetched: The number of runs that the query returned.
        run_names_sample: The first eight run names, in sorted order.
    """

    entity: str
    project: str
    group: str | None
    scaling_tag: str | None
    runs_fetched: int
    run_names_sample: list[str]

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the record to a plain dictionary.

        Returns:
            The dictionary.
        """
        return asdict(self)


def fetch_campaign_runs(
    manifest: CampaignManifest,
    *,
    entity: str,
    project: str,
    group: str | None = None,
    scaling_tag: str | None = None,
) -> tuple[list[Run], dict[str, Run], str | None]:
    """
    Fetch the W&B runs of a campaign from the tracker group of its manifest.

    Args:
        manifest: The campaign manifest.
        entity: The W&B entity.
        project: The W&B project.
        group: The group to use in place of ``launcher.tracker_group``. ``None`` uses
            the manifest group.
        scaling_tag: Keep only the runs that carry this tag. ``None`` keeps every run.

    Returns:
        The runs, the runs keyed by name, and the group that was used.

    Raises:
        ValueError: If neither ``group`` nor the manifest names a tracker group.
    """
    group_used = tracker_group_from_manifest(manifest, explicit_group=group)
    if not group_used:
        raise ValueError(
            "manifest launcher.tracker_group is required (or pass --group)"
        )
    runs = fetch_runs(
        entity=entity,
        project=project,
        group=group_used,
        tag=scaling_tag,
    )
    by_name = index_runs_by_name(runs)
    return runs, by_name, group_used


def export_cooldown_rows(
    manifest: CampaignManifest,
    *,
    entity: str,
    project: str,
    group: str | None = None,
    scaling_tag: str | None = None,
) -> tuple[list[CooldownExportRow], WandbExportMeta]:
    """
    Export one row for each cooldown of a manifest, at its isoflop endpoint.

    Args:
        manifest: The campaign manifest.
        entity: The W&B entity.
        project: The W&B project.
        group: The group to use in place of ``launcher.tracker_group``. ``None`` uses
            the manifest group.
        scaling_tag: Keep only the runs that carry this tag. ``None`` keeps every run.

    Returns:
        The rows, in the order of the manifest, and a record of what was fetched.
    """
    seeds = {seed.seed_id: seed for seed in manifest.seed_runs}
    runs, by_name, group_used = fetch_campaign_runs(
        manifest,
        entity=entity,
        project=project,
        group=group,
        scaling_tag=scaling_tag,
    )

    rows: list[CooldownExportRow] = []
    for entry in manifest.cooldown_points:
        run, _via = resolve_wandb_run(
            entry.cooldown_id,
            by_name=by_name,
            paths_run_dir=entry.paths_run_dir,
            entity=entity,
            project=project,
        )
        row = build_cooldown_export_row(entry, run=run, seeds=seeds)
        if run is None and _via == "local_id_unresolved":
            row.status_detail = "tracker_run.json present but API lookup failed"
        rows.append(row)

    meta = WandbExportMeta(
        entity=entity,
        project=project,
        group=group_used,
        scaling_tag=scaling_tag,
        runs_fetched=len(runs),
        run_names_sample=sorted(by_name)[:8],
    )
    return rows, meta
