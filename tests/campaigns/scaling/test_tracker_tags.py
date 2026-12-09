# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.scaling.tracker_tags`: the tracker group and tags a campaign run
carries."""

from __future__ import annotations

from neurde.campaigns.scaling.campaign_schema import LauncherConfig
from neurde.campaigns.scaling.tracker_tags import (
    hydra_tracker_tags_override,
    scaling_tracker_tags,
    tracker_group_from_manifest,
)
from tests.support.campaigns import campaign_manifest


def test_tracker_group_from_manifest() -> None:
    manifest = campaign_manifest(
        launcher=LauncherConfig(tracker_group="cylinder_learned_closure_G_scaling")
    )
    assert tracker_group_from_manifest(manifest) == "cylinder_learned_closure_G_scaling"
    assert (
        tracker_group_from_manifest(manifest, explicit_group="override") == "override"
    )


def test_scaling_tracker_tags_and_override() -> None:
    tags = scaling_tracker_tags(
        campaign="cylinder_learned_closure_G",
        phase="cooldown",
        width=128,
        budget_label="b1e15",
    )
    assert "scaling" in tags
    assert "campaign:cylinder_learned_closure_G" in tags
    assert "phase:cooldown" in tags
    assert "width:128" in tags
    assert "budget:b1e15" in tags
    assert hydra_tracker_tags_override(tags).startswith("launch.tracker.tags=[")
