# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Build the W&B tags and the Hydra override that label scaling campaign runs.

The module also picks the tracker group of a manifest. This is a separate file because
the submit script and the W&B export both import it, and it holds no campaign state.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from neurde.campaigns.scaling.manifest import CampaignManifest

Phase = Literal["seed", "cooldown"]


def scaling_tracker_tags(
    *,
    campaign: str,
    phase: Phase,
    width: int,
    budget_label: str | None = None,
) -> list[str]:
    """
    Build the stable W&B tags of a run, for API queries.

    W&B accepts tags of at most 64 characters. The function does not check the length.

    Args:
        campaign: The name of the campaign.
        phase: The phase of the run: ``seed`` or ``cooldown``.
        width: The primary width of the point.
        budget_label: The label of the FLOP budget. Only a ``cooldown`` run uses it.

    Returns:
        The tags: ``scaling``, the campaign, the phase and the width, and for a cooldown
        with a budget label, the budget.
    """
    tags = [
        "scaling",
        f"campaign:{campaign}",
        f"phase:{phase}",
        f"width:{int(width)}",
    ]
    if phase == "cooldown" and budget_label:
        tags.append(f"budget:{budget_label}")
    return tags


def hydra_tracker_tags_override(tags: list[str]) -> str:
    """
    Render the Hydra override for ``launch.tracker.tags``.

    Args:
        tags: The tags.

    Returns:
        The override string.
    """
    inner = ",".join(tags)
    return f"launch.tracker.tags=[{inner}]"


def tracker_group_from_manifest(
    manifest: CampaignManifest,
    *,
    explicit_group: str | None = None,
) -> str | None:
    """
    Pick the W&B group of a campaign.

    Args:
        manifest: The campaign manifest.
        explicit_group: A group that the caller names. It wins over the manifest.

    Returns:
        The group, or ``None`` when neither the caller nor the manifest names one.
    """
    return explicit_group or manifest.launcher.tracker_group
