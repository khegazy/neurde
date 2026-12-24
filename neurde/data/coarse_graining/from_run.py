# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Build a ``CoarseGrainConfig`` from a composed Hydra run.

``coarse_grain_config_for_run`` resolves the input file, the output directory and the
target grid of a run. ``resolve_targets_spatial`` picks the target grid.

It is separate from ``config.py`` because it reads the run config, the dataset paths and
the manifest, and the settings model reads none of them. ``neurde.apps.coarse_grain`` and
the grid campaign import it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from neurde.config.run_models import NeurdeRunConfig
from neurde.config.task_models import (
    CoarseGrainSettings,
    CoarseGrainTaskConfig,
    TierLayout,
)
from neurde.data.coarse_graining.config import CoarseGrainConfig, coarse_grain_backend
from neurde.io.dataset.layout import (
    ROLLOUT_BP,
    full_tier_directory,
    is_full_tier,
    tier_directory,
)
from neurde.io.dataset.manifest import manifest_resolve_relative
from neurde.io.dataset.paths import simulation_dir
from neurde.io.dataset.resolve import (
    resolve_dataset_file,
    spatial_resolution_for_tier,
)


def _resolve_source_spatial(
    run_cfg: NeurdeRunConfig,
    source_tier: int | str | None,
) -> list[int] | None:
    simulate_grid = run_cfg.simulation.discretization.spatial.grid
    return spatial_resolution_for_tier(
        source_tier,
        simulate_grid=list(simulate_grid) if simulate_grid is not None else None,
    )


def _resolve_adios2_input_file(
    run_cfg: NeurdeRunConfig,
    directory: Path,
    source_tier: int | str | None,
) -> Path:
    source_spatial = _resolve_source_spatial(run_cfg, source_tier)
    manifest_rel = manifest_resolve_relative(
        directory,
        data_tier=source_tier,
        spatial_resolution=source_spatial,
    )
    candidates = []
    if manifest_rel:
        candidates.append(directory / manifest_rel)
    if is_full_tier(source_tier):
        candidates.extend(
            [
                full_tier_directory(directory) / ROLLOUT_BP,
            ]
        )
    elif source_spatial is not None:
        candidates.append(tier_directory(directory, source_spatial) / ROLLOUT_BP)
    for candidate in candidates:
        if candidate.is_dir() or candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No ADIOS2 source rollout found for source_tier={source_tier!r} under "
        f"{directory}."
    )


def resolve_targets_spatial(
    run_cfg: NeurdeRunConfig,
    explicit: list[int] | None,
) -> list[int]:
    """
    Pick the spatial target grid of a coarse-graining run.

    Args:
        run_cfg: The composed run. Its case can set ``coarse_grain.targets_spatial``.
        explicit: The target grid the caller asks for, or None.

    Returns:
        ``explicit`` when given, else the default of the case, as a list of cell counts.

    Raises:
        ValueError: If ``explicit`` is None and the case sets no default.
    """
    if explicit is not None:
        return list(explicit)
    case_defaults = run_cfg.simulation.coarse_grain or {}
    default_targets = case_defaults.get("targets_spatial")
    if default_targets is not None:
        return [int(x) for x in default_targets]
    raise ValueError(
        "coarse_grain requires targets_spatial. Set data_tier=<tier> "
        "or override task.targets_spatial=[N,N]."
    )


def coarse_grain_config_for_run(
    run_cfg: NeurdeRunConfig,
    targets_spatial: list[int] | None = None,
    *,
    tier_layout: TierLayout = "tiers",
    input_file: Path | str | None = None,
) -> CoarseGrainConfig:
    """
    Build the coarse-graining settings of a run.

    The input file is ``input_file``, else ``paths.dataset_path`` of the run, else the
    rollout of the simulation directory for the source tier. The output goes to
    ``tier_layout``. A coarse-grain task of the run supplies its own settings and
    replaces ``tier_layout``.

    Args:
        run_cfg: The composed run.
        targets_spatial: Cells of the coarse grid along each spatial axis. None takes
            the task or the case default.
        tier_layout: Where the output goes. A coarse-grain task of the run replaces it.
        input_file: The rollout to coarsen. None resolves it from the run.

    Returns:
        The settings. The IO settings are those of the run.
    """
    directory = simulation_dir(run_cfg)
    task = run_cfg.task
    output_dir: str | None = None
    simulation_dir_override: str | None = None
    kwargs: dict[str, Any] = {}
    if isinstance(task, CoarseGrainTaskConfig):
        targets_spatial = targets_spatial or task.targets_spatial
        tier_layout = task.tier_layout
        input_file = input_file or task.input_file
        source_tier = task.source_tier
        output_dir = task.output_dir
        simulation_dir_override = task.simulation_dir
        kwargs = task.model_dump(include=set(CoarseGrainSettings.model_fields))
    else:
        source_tier = "full"
    targets = resolve_targets_spatial(run_cfg, targets_spatial)

    explicit_input = input_file or run_cfg.paths.dataset_path
    if explicit_input is None:
        if coarse_grain_backend(run_cfg.io) == "adios2":
            input_path = _resolve_adios2_input_file(run_cfg, directory, source_tier)
        else:
            relative = resolve_dataset_file(directory, data_tier=source_tier)
            input_path = directory / relative
    else:
        input_path = Path(explicit_input).expanduser().resolve()

    if output_dir is None:
        output_dir_path = directory
    else:
        output_dir_path = Path(output_dir).expanduser().resolve()
    if simulation_dir_override is None:
        simulation_dir_path = directory
    else:
        simulation_dir_path = Path(simulation_dir_override).expanduser().resolve()

    return CoarseGrainConfig(
        input_file=input_path,
        output_dir=output_dir_path,
        simulation_dir=simulation_dir_path,
        tier_layout=tier_layout,
        targets_spatial=targets,
        io=run_cfg.io,
        **kwargs,
    )
