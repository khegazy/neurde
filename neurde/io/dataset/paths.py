# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Name the simulation directory of a run and file a run config under it.

A simulation directory is ``{data_root}/{group}/{case_id}/{identity_key}``. This module
computes the ``{group}/{case_id}/{identity_key}`` part from the run and sets it on the
config.

The Hydra compose step files each config here, and the simulation runner reads the
directory back. The file is separate from ``layout.py`` so that the layout names stay
free of the run config and the identity code.
"""

from __future__ import annotations

from pathlib import Path

from neurde.config.components.training import SYNTHETIC_DATA_TYPE
from neurde.config.run_models import NeurdeRunConfig
from neurde.config.task_models import rollout_dataset
from neurde.context.identity import Identity
from neurde.io.dataset.layout import full_tier_rollout_path
from neurde.utils.fs import as_path


def simulation_subdir_from_run(run_cfg: NeurdeRunConfig) -> str:
    """
    Return the ``<group>/<case>/<identity key>`` subdirectory of a run.

    The path is ``simulation_subdir``, the part of the simulation directory below
    ``paths.data_root``.

    The key comes from :class:`~neurde.context.identity.Identity`, which hashes the run
    by concern. It leaves out the unit system. The same run recorded in SI and in CGS is
    the same data written differently, and the attributes of the file say which. Hashing
    the unit system would file a re-recording in another system as a different dataset.

    Args:
        run_cfg: The run config.

    Returns:
        The path, as a string.

    Raises:
        ValueError: If ``group`` or ``id`` is empty.
    """
    group = run_cfg.simulation.group or ""
    if not group:
        raise ValueError("group is required for simulation_subdir")
    if not run_cfg.simulation.id:
        raise ValueError("id is required for simulation_subdir")
    return str(Path(group) / run_cfg.simulation.id / Identity.from_run(run_cfg).key)


def require_simulation_dir_of_run(run_cfg: NeurdeRunConfig) -> None:
    """
    Refuse a run whose simulation directory is not named by its own identity key.

    Compose named the directory from the config. The identity comes from the config as
    it is now. They differ only if the run changed after compose. Data would then be
    filed under another run's name.

    Args:
        run_cfg: The run config.

    Raises:
        ValueError: If the name of the simulation directory is not the identity key of
            the run.
    """
    directory = simulation_dir(run_cfg)
    key = Identity.from_run(run_cfg).key
    if directory.name != key:
        raise ValueError(
            f"{directory} is not named by this run's identity ({key}): the run was "
            "changed after it was composed."
        )


def simulation_dir(run_cfg: NeurdeRunConfig) -> Path:
    """
    Return the absolute simulation directory of a run.

    The directory is ``paths.data_root`` joined with ``simulation_subdir``. When
    that is unset, the function computes the subdirectory from the run.

    Args:
        run_cfg: The run config.

    Returns:
        The resolved simulation directory, which holds the rollouts of the run.
    """
    subdir = run_cfg.simulation.simulation_subdir or simulation_subdir_from_run(run_cfg)
    return (as_path(run_cfg.paths.data_root) / subdir).resolve()


def simulation_rollout_path(run_cfg: NeurdeRunConfig) -> Path:
    """
    Return the rollout file that a simulate run writes.

    Args:
        run_cfg: The run config. ``io.backend`` names the file.

    Returns:
        The path of the rollout file in the full tier of the simulation directory.
    """
    return full_tier_rollout_path(
        simulation_dir(run_cfg), backend=run_cfg.io.backend.lower()
    )


def apply_simulation_paths(run_cfg: NeurdeRunConfig) -> NeurdeRunConfig:
    """
    Return a copy of a run config, filed under its identity.

    The copy sets ``simulation_subdir``. For a train or eval task it also sets the
    dataset that the task reads its rollouts from. A synthetic dataset reads none.

    Args:
        run_cfg: The run config. The function does not change it.

    Returns:
        The filed copy.
    """
    # A run that names its datasets was given the directory it reads.
    given = run_cfg.simulation.simulation_subdir if run_cfg.data else None
    subdir = given or simulation_subdir_from_run(run_cfg)
    run_cfg = run_cfg.model_copy(deep=True)
    run_cfg.simulation.simulation_subdir = subdir
    dataset = rollout_dataset(run_cfg.task)
    if dataset is not None and dataset.data_type != SYNTHETIC_DATA_TYPE:
        dataset.simulation = subdir
    return run_cfg
