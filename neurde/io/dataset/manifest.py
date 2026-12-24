# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Read and write ``manifest.yaml``, which records the active rollout file of each tier.

The manifest of a simulation directory names the file that each tier reads. The
simulation runner publishes a slot when a run stops. The grid campaign, the dataset
index and the file lookup read the manifest. The file is separate so that the path names
of ``layout.py`` stay free of YAML and of the manifest model.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from neurde.io.dataset.layout import (
    FULL_TIER,
    SIMULATION_CHECKPOINT_DIR,
    relative_slot_path,
    rollout_output_exists,
    tier_key,
)

MANIFEST_FILE = "manifest.yaml"
MANIFEST_VERSION = 1


class ActiveSlots(BaseModel):
    """The rollout file of each tier of a simulation, relative to its directory."""

    model_config = ConfigDict(extra="forbid")

    # The file of the full tier, relative to the simulation directory. None before a run
    # publishes it.
    full: str | None = None
    # The file of each numeric tier, by tier key, relative to the simulation directory.
    tiers: dict[str, str] = Field(default_factory=dict)


class Manifest(BaseModel):
    """What a simulation directory records about the rollouts it holds."""

    model_config = ConfigDict(extra="forbid")

    # The version of the manifest format.
    version: int = MANIFEST_VERSION
    # The ``<group>/<case>`` path of the case that ran.
    simulation_name: str | None = None
    # The ``<group>/<case>/<identity key>`` path of the data of the run.
    simulation_subdir: str | None = None
    # The identity key that names the simulation directory.
    identity_key: str | None = None
    # The active rollout file of each tier.
    active: ActiveSlots = Field(default_factory=ActiveSlots)
    # The UTC time of the last publish, in ISO 8601 form.
    updated_at: str | None = None

    def relative_path(self, tier_key_name: str) -> str | None:
        """
        Return the active file of a tier.

        Args:
            tier_key_name: The key of the tier. ``full`` selects the full tier.

        Returns:
            The file, relative to the simulation directory, or ``None`` when no run
            published one.
        """
        if tier_key_name == FULL_TIER:
            return self.active.full
        return self.active.tiers.get(tier_key_name)


def manifest_path(simulation_dir: Path) -> Path:
    """
    Return the manifest file of a simulation directory.

    Args:
        simulation_dir: The simulation directory.

    Returns:
        The path ``<simulation_dir>/manifest.yaml``.
    """
    return Path(simulation_dir) / MANIFEST_FILE


def load_manifest(simulation_dir: Path) -> Manifest | None:
    """
    Load the manifest of a simulation directory.

    Args:
        simulation_dir: The simulation directory.

    Returns:
        The manifest, or ``None`` when the directory has none.
    """
    path = manifest_path(simulation_dir)
    if not path.is_file():
        return None
    return Manifest.model_validate(yaml.safe_load(path.read_text()))


def publish_slot(
    simulation_dir: Path,
    tier_key_name: str,
    *,
    relative_path: str | None = None,
    simulation_name: str | None = None,
    simulation_subdir: str | None = None,
    identity_key: str | None = None,
) -> Path:
    """
    Record a rollout file as the active file of a tier.

    The function creates the manifest when it is missing. It keeps each of
    ``simulation_name``, ``simulation_subdir`` and ``identity_key`` that the call leaves
    ``None``. It sets the version and stamps ``updated_at`` with the current UTC time.

    Args:
        simulation_dir: The simulation directory.
        tier_key_name: The key of the tier. ``full`` selects the full tier.
        relative_path: The file, relative to *simulation_dir*. ``None`` selects the
            default slot path of the tier.
        simulation_name: The ``<group>/<case>`` path of the case that ran.
        simulation_subdir: The ``<group>/<case>/<identity key>`` path of the run's data.
        identity_key: The identity key of the run.

    Returns:
        The resolved path of the published file.
    """
    rel = relative_path or relative_slot_path(tier_key_name)
    manifest = load_manifest(simulation_dir) or Manifest()
    if tier_key_name == FULL_TIER:
        manifest.active.full = rel
    else:
        manifest.active.tiers[tier_key_name] = rel
    manifest.simulation_name = (
        simulation_name if simulation_name is not None else manifest.simulation_name
    )
    manifest.simulation_subdir = (
        simulation_subdir
        if simulation_subdir is not None
        else manifest.simulation_subdir
    )
    manifest.identity_key = (
        identity_key if identity_key is not None else manifest.identity_key
    )
    manifest.version = MANIFEST_VERSION
    manifest.updated_at = datetime.now(UTC).isoformat()
    path = manifest_path(simulation_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(manifest.model_dump(), sort_keys=False, default_flow_style=False)
    )
    return (simulation_dir / rel).resolve()


def tier_complete(simulation_dir: Path, tier_key_name: str) -> bool:
    """
    Tell whether a run published the rollout of a tier and the file exists.

    Args:
        simulation_dir: The simulation directory.
        tier_key_name: The key of the tier.

    Returns:
        True when the manifest names a file for the tier and that file is on disk.
    """
    manifest = load_manifest(simulation_dir)
    relative = None if manifest is None else manifest.relative_path(tier_key_name)
    return relative is not None and rollout_output_exists(simulation_dir / relative)


def simulation_complete(simulation_dir: Path) -> bool:
    """
    Tell whether a simulation directory holds a rollout that ran to its end.

    The run publishes its rollout in the manifest when it stops. It removes its
    checkpoints only when it ran to its end. So an interrupted run leaves a published
    rollout and a checkpoint to resume from.

    Args:
        simulation_dir: The simulation directory.

    Returns:
        True when the full tier is published and on disk, and no checkpoint remains.
    """
    if not tier_complete(simulation_dir, FULL_TIER):
        return False
    checkpoints = simulation_dir / SIMULATION_CHECKPOINT_DIR
    return not (checkpoints.is_dir() and any(checkpoints.iterdir()))


def manifest_resolve_relative(
    simulation_dir: Path,
    *,
    data_tier: int | str | None = None,
    spatial_resolution: list[int] | tuple[int, ...] | None = None,
) -> str | None:
    """
    Return the manifest path of the requested tier, if the manifest declares one.

    Args:
        simulation_dir: The simulation directory.
        data_tier: The tier request, as :func:`~neurde.io.dataset.layout.tier_key` reads
            it.
        spatial_resolution: The cells along each axis of the requested tier.

    Returns:
        The file, relative to the simulation directory, or ``None`` when there is no
        manifest or it does not name the tier.
    """
    manifest = load_manifest(simulation_dir)
    if manifest is None:
        return None
    key = tier_key(
        list(spatial_resolution) if spatial_resolution is not None else None,
        data_tier=data_tier,
    )
    return manifest.relative_path(key)
