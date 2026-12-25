# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Composition of a Hydra config into a validated :class:`NeurdeRunConfig`.

Hydra's ``defaults:`` mechanism loads the composable config groups onto the root and
onto the keys of the simulation. Examples are ``physics``, ``collision``, ``lattice``, ``model``,
``io``, ``optimizer``, ``scheduler`` and ``gradient_clipping``. Then
:func:`finalize_composed_cfg` runs these steps:

1. Merge the derived optimal grid (:func:`apply_optimal_grid`).
2. Replace each ``cell`` address by the position of that cell's middle.
3. Validate the boundary conditions of the case.
4. Settle the solver and the convection selector on the case
   (:func:`apply_case_physics`).
5. Build ``task.train`` and ``task.eval`` from the task recipe and the simulation's
   groups.
6. Promote the root optimizer, scheduler, gradient clipping and augmentation into
   ``task.train``.
7. Fold the blocks a case carries, and its ``drive:`` entries, into the root blocks.
8. Resolve the data tier of the task datasets and the weights references.

This file is the compose spine that the apps and the campaign launchers import. It
orders the steps. The steps with a concern of their own live in the neighbouring files.
"""

from __future__ import annotations

from collections.abc import Sequence

from omegaconf import DictConfig, OmegaConf, open_dict

from neurde.checkpoints.files import resolve_weights_ref
from neurde.config.plain import to_plain_dict
from neurde.config.project import Project
from neurde.config.run_models import NeurdeRunConfig
from neurde.config.simulation_models import SIMULATION_KEYS
from neurde.config.task_models import (
    EVAL_TASKS,
    TRAIN_TASKS,
    TrainComponentTaskConfig,
    task_label,
)
from neurde.io.dataset.paths import apply_simulation_paths
from neurde.io.dataset.resolve import spatial_resolution_for_tier
from neurde.runtime.hydra.case_bc import finalize_composed_case_bc
from neurde.runtime.hydra.case_physics import apply_case_physics
from neurde.runtime.hydra.cell_addresses import resolve_cell_addresses
from neurde.runtime.hydra.mixture import with_members
from neurde.runtime.hydra.optimal_grid import MARKER_KEY, apply_optimal_grid
from neurde.runtime.hydra.overrides import (
    CLEARED_BLOCKS,
    NEW_BLOCKS,
    REMOVED_BLOCKS,
    rewrite_overrides,
)
from neurde.runtime.hydra.plugins import require_project_plugins
from neurde.runtime.hydra.recorded_case import apply_recorded_case
from neurde.runtime.hydra.recorded_model import apply_recorded_model
from neurde.runtime.hydra.standalone import compose_in_dir
from neurde.runtime.hydra.task_recipe import apply_task_recipe
from neurde.runtime.run_checks import check_run_against_registries


def promote_training_sections(
    cfg: DictConfig,
) -> None:
    """
    Move the root training presets into ``task.train``.

    The root optimizer, scheduler and gradient clipping go into ``task.train``, and the
    root ``augmentation`` goes into ``task.train.dataset``. Hydra loads the presets as
    native config groups at the root level. This function moves them to where the
    training code expects them. What the command line already set there wins, as in
    ``task.train.optimizer.lr``. The function does nothing for a task that does not
    train.

    Args:
        cfg: The composed root config, which the function updates in place.
    """
    task_name = OmegaConf.select(cfg, "task.name")
    if task_name not in TRAIN_TASKS:
        return
    targets = {
        "optimizer": "task.train.optimizer",
        "scheduler": "task.train.scheduler",
        "gradient_clipping": "task.train.gradient_clipping",
        "augmentation": "task.train.dataset.augmentation",
    }
    with open_dict(cfg):
        for key, target in targets.items():
            block = cfg.get(key)
            if block:
                chosen = OmegaConf.select(cfg, target) or {}
                OmegaConf.update(
                    cfg, target, OmegaConf.merge(block, chosen), merge=False
                )


def apply_data_tier_to_task_datasets(cfg: DictConfig) -> None:
    """
    Apply the data tier to the datasets of the task.

    The tier is the root ``data_tier``, else ``data_tier``. A root tier is copied
    onto ``data_tier`` when the case has none. The function sets the
    ``spatial_resolution`` and the ``data_tier`` of the train or eval dataset from the
    tier. For ``coarse_grain`` it sets ``task.targets_spatial`` when that is unset. It
    does not touch ``file_name``.

    Args:
        cfg: The composed root config, which the function updates in place.
    """
    tier = OmegaConf.select(cfg, "data_tier")
    if tier is None:
        return
    simulate_grid = OmegaConf.select(cfg, "discretization.spatial.grid")
    spatial = spatial_resolution_for_tier(
        tier,
        simulate_grid=list(simulate_grid) if simulate_grid is not None else None,
    )
    if spatial is None:
        return
    task_name = OmegaConf.select(cfg, "task.name")
    targets: list[str] = []
    if task_name in TRAIN_TASKS:
        targets.append("task.train.dataset")
    elif task_name in EVAL_TASKS:
        targets.append("task.eval.dataset")
    elif task_name == "coarse_grain":
        if OmegaConf.select(cfg, "task.targets_spatial") is None:
            with open_dict(cfg):
                OmegaConf.update(cfg, "task.targets_spatial", spatial, merge=True)
        return
    with open_dict(cfg):
        for target in targets:
            block = OmegaConf.select(cfg, target)
            if block is None:
                continue
            OmegaConf.update(
                cfg,
                target,
                {"spatial_resolution": spatial, "data_tier": tier},
                merge=True,
            )
            sp = OmegaConf.select(cfg, f"{target}.model_discretization.spatial")
            if sp is not None:
                with open_dict(sp):
                    if sp.get("type") in (None, "data") or sp.get("grid") is not None:
                        sp.grid = spatial
                        if sp.get("resolution") is None:
                            sp.resolution = 1


def strip_dataset_file_names(cfg: DictConfig) -> None:
    """
    Remove ``file_name`` from the composed task datasets.

    The run resolves the file name at load time.

    Args:
        cfg: The composed root config, which the function updates in place.
    """
    task_name = OmegaConf.select(cfg, "task.name")
    paths: list[str] = []
    if task_name in TRAIN_TASKS:
        paths.append("task.train.dataset")
    elif task_name in EVAL_TASKS:
        paths.append("task.eval.dataset")
    with open_dict(cfg):
        for path in paths:
            block = OmegaConf.select(cfg, path)
            if block is not None and "file_name" in block:
                del block.file_name


def remove_blocks(cfg: DictConfig) -> None:
    """
    Take out the blocks that the command line deleted or set to ``null``.

    Args:
        cfg: The composed root config, which the function updates in place.

    Raises:
        ValueError: If a ``~<block>`` names a block that the run does not have.
    """
    with open_dict(cfg):
        removed = cfg.pop(REMOVED_BLOCKS, None) or []
        cleared = cfg.pop(CLEARED_BLOCKS, None) or []
        for name in removed:
            if name not in cfg:
                raise ValueError(f"~{name}: the run has no such block")
        for name in (*removed, *cleared):
            cfg.pop(name, None)
        for name, block in (cfg.pop(NEW_BLOCKS, None) or {}).items():
            cfg[name] = block


def finalize_composed_cfg(cfg: DictConfig) -> None:
    """
    Run all post-Hydra compose steps, once, to produce a runtime-ready config.

    Args:
        cfg: The composed root config, which the function updates in place.
    """
    # A training run that names its datasets reads its case from their record.
    apply_recorded_case(cfg)
    # An evaluation reads its model from the run that wrote its weights.
    apply_recorded_model(cfg)
    remove_blocks(cfg)

    # A derived (optimal) grid, before anything reads the grid or the units.
    apply_optimal_grid(cfg)

    # A position the case gives as the cell it is in, as the position of that cell's middle.
    resolve_cell_addresses(cfg)

    # Validate the boundary conditions (face-first form, and the finite-volume axis map).
    finalize_composed_case_bc(cfg)

    # The solver and the convection selector, settled on the case.
    apply_case_physics(cfg)

    # Train/eval recipes from the simulation's groups, under what the command line put on task.*.
    apply_task_recipe(cfg)
    with open_dict(cfg):
        # The case's sampling profile and forecast horizons went into the recipe.
        for key in ("sampling", "forecast"):
            cfg.pop(key, None)

    # Optimizer/scheduler/gradient-clipping promotion (presets loaded natively
    # by Hydra via the task defaults list).
    promote_training_sections(cfg)

    # A coarse-graining case's own settings, under what the command line put on task.*
    # (the task preset carries none, so what task.* has is what was typed).
    if OmegaConf.select(cfg, "task.name") == "coarse_grain":
        with open_dict(cfg):
            cfg.task = OmegaConf.merge(cfg.get("coarse_grain") or {}, cfg.task)

    # Dataset tier / simulation-subdir / path resolution.
    apply_data_tier_to_task_datasets(cfg)
    strip_dataset_file_names(cfg)

    # Each weights entry names the checkpoint file it starts from, so the run records
    # the file it used rather than the directory it was pointed at.
    with open_dict(cfg):
        for name, ref in (cfg.get("weights") or {}).items():
            cfg.weights[name] = str(resolve_weights_ref(ref, name))


COMPOSE_ONLY_KEYS = (
    "check_yes",
    "check_synthetic",
    # Root-level training presets, promoted into task.train at compose.
    "optimizer",
    "scheduler",
    "gradient_clipping",
    "augmentation",
    "surrogate",
    # Root-level helpers consumed at compose, not at runtime.
    "plugins",
    MARKER_KEY,
)
"""The root keys that compose consumes and the run does not carry."""


def run_config_of(cfg: DictConfig) -> NeurdeRunConfig:
    """
    Validate a finalized composed config and file it under its identity.

    The validation is the model's, then the checks against the registries
    (:func:`~neurde.runtime.run_checks.check_run_against_registries`). The filing is
    :func:`~neurde.io.dataset.paths.apply_simulation_paths`.

    Args:
        cfg: The finalized composed config.

    Returns:
        The run that the config states. The compose-only keys are removed.
    """
    run_cfg = NeurdeRunConfig.model_validate(run_fields(cfg))
    check_run_against_registries(run_cfg)
    return apply_simulation_paths(run_cfg)


def run_fields(cfg: DictConfig) -> dict[str, object]:
    """
    The fields of :class:`NeurdeRunConfig` that a finalized composed config states.

    Args:
        cfg: The finalized composed config.

    Returns:
        The config without its compose-only keys, the keys of the simulation gathered
        under ``simulation``.

    Raises:
        ValueError: If a key of the simulation is spelled with a prefix.
    """
    plain = to_plain_dict(cfg)
    for key in COMPOSE_ONLY_KEYS:
        plain.pop(key, None)
    for prefix in ("case", "simulation"):
        if plain.get(prefix):
            raise ValueError(
                f"a key of the simulation has no {prefix}. prefix: "
                f"{sorted(plain[prefix])}"
            )
    plain["simulation"] = {
        key: plain.pop(key) for key in SIMULATION_KEYS & plain.keys()
    }
    return plain


def compose_hydra(
    overrides: list[str] | None = None,
    *,
    config_name: str = "config",
) -> DictConfig:
    """
    Compose the config for some overrides from the project, not yet finalized.

    This is the config that an app is handed. An override that sets ``plugins`` is
    refused with a ``ValueError`` (:func:`~neurde.runtime.hydra.plugins.require_project_plugins`),
    as it is in every app.

    Args:
        overrides: The overrides as a user types them, or ``None``.
        config_name: Name of the root config file, without the ``.yaml`` suffix.

    Returns:
        The composed config.
    """
    project = Project.current()
    cfg = compose_in_dir(
        project.configs, rewrite_overrides(overrides), config_name=config_name
    )
    if config_name == "config":
        require_project_plugins(cfg, project)
    return cfg


def compose_launch(overrides: Sequence[str]) -> DictConfig:
    """
    Compose the launch preset that some overrides select, with no case and no task.

    A campaign launches runs whose case or task it does not know yet. It still has to know
    how to submit them. The function reads the last ``launch=<preset>`` of *overrides* and
    every ``launch.<key>=<value>`` and ``~launch.<key>`` after it, and ignores the others.
    Hydra composes the preset itself, so a preset that lists ``defaults`` inherits from
    the presets it names, and an override of a leaf wins over the preset.

    Args:
        overrides: The overrides of a run, as a user types them. Any of them may name
            something other than the launch.

    Returns:
        The ``launch`` block, composed and not finalized.

    Raises:
        ValueError: If *overrides* choose no ``launch=`` preset.
    """
    choice = None
    leaves = []
    for item in overrides:
        key, sep, value = item.partition("=")
        bare = key.lstrip("+")
        if bare == "launch" and sep:
            choice = value
        elif bare.startswith("launch.") and sep:
            leaves.append(f"++{bare}={value}")
        elif key.startswith("~launch."):
            leaves.append(item)
    if choice is None:
        raise ValueError(
            "no launch=<preset> among the overrides: nothing selects a launch"
        )
    cfg = compose_in_dir(
        Project.current().configs, [f"+launch={choice}", *leaves], config_name=None
    )
    return cfg.launch


def compose_cfg(
    overrides: list[str] | None = None,
    *,
    config_name: str = "config",
) -> DictConfig:
    """
    Compose a config and finalize it.

    Args:
        overrides: The overrides as a user types them, or ``None``.
        config_name: Name of the root config file, without the ``.yaml`` suffix.

    Returns:
        The result of :func:`compose_hydra`, finalized.
    """
    cfg = compose_hydra(overrides, config_name=config_name)
    finalize_composed_cfg(cfg)
    return cfg


def compose_run_config(
    overrides: list[str] | None = None,
    *,
    run_dir: str | None = None,
    config_name: str = "config",
) -> NeurdeRunConfig:
    """
    Compose, finalize and validate a run config, with the cases it mixes.

    Args:
        overrides: The overrides as a user types them, or ``None``.
        run_dir: Value for ``paths.run_dir``, or ``None`` to keep the composed one.
        config_name: Name of the root config file, without the ``.yaml`` suffix.

    Returns:
        The validated run. A run that lists several cases in ``data`` carries them all.
    """
    cfg = compose_cfg(overrides, config_name=config_name)
    if run_dir is not None:
        OmegaConf.update(cfg, "paths.run_dir", run_dir, merge=True)
    return compose_mixture(run_config_of(cfg), overrides or [])


def compose_mixture(
    run_cfg: NeurdeRunConfig, overrides: Sequence[str]
) -> NeurdeRunConfig:
    """
    Make a run read the rollouts of every dataset it lists in ``data``.

    Each other dataset is composed from the same overrides with only ``data`` swapped.
    So an override of the simulation reaches every one.

    Args:
        run_cfg: The run for the first case of ``data``.
        overrides: The overrides that composed ``run_cfg``.

    Returns:
        ``run_cfg`` unchanged when ``data`` is empty, else ``run_cfg`` with the other cases as
        its mixture.
    """
    if len(run_cfg.data) < 2:
        return run_cfg
    shared = [
        item
        for item in overrides
        if item.partition("=")[0].lstrip("+") not in ("sim", "data", "group", "id")
        and not item.startswith("hydra.")
    ]
    return with_members(
        run_cfg,
        [compose_run_config([*shared, f"data=[{e}]"]) for e in run_cfg.data[1:]],
    )


def tracker_run_name(run_cfg: NeurdeRunConfig) -> str:
    """
    Name the tracker run of a run config.

    Args:
        run_cfg: The validated run.

    Returns:
        The case id, then the task label, and the population for a closure. A
        mixture adds ``+N`` to the case id, where ``N`` counts the other cases.
    """
    task = run_cfg.task
    cases = (
        f"{run_cfg.simulation.id}+{len(run_cfg.data) - 1}"
        if len(run_cfg.data) > 1
        else run_cfg.simulation.id
    )
    if isinstance(task, TrainComponentTaskConfig) and task.target == "closure":
        return f"{cases}_{task_label(task)}_{task.population}"
    return f"{cases}_{task_label(task)}"
