# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Compose the standalone apps' Hydra configs (``configs/standalone/``) without
launching the app."""

from __future__ import annotations

from neurde.config.periodic_flow_analyze_models import PeriodicFlowAnalyzeRunConfig
from neurde.config.project import Project
from neurde.config.rollout_viz_models import RolloutVizRunConfig
from neurde.runtime.hydra.standalone import compose_in_dir, materialize_standalone_plain

STANDALONE_DIR = Project.current().configs / "standalone"


def compose_periodic_flow_analyze_config(
    overrides: list[str] | None = None,
) -> PeriodicFlowAnalyzeRunConfig:
    """The analyze app's config as its entry point composes it (no case)."""
    cfg = compose_in_dir(
        STANDALONE_DIR, overrides or [], config_name="analyze_periodic_flow"
    )
    return PeriodicFlowAnalyzeRunConfig.model_validate(
        materialize_standalone_plain(cfg)
    )


def compose_rollout_viz_config(
    overrides: list[str] | None = None,
) -> RolloutVizRunConfig:
    """
    The visualize app's config (no physics case).

    ``task.*`` overrides are additions (``+task.*``): the composed config has no task to
    override.
    """
    prepared = [
        f"+{item}" if item.startswith("task.") else item for item in overrides or []
    ]
    cfg = compose_in_dir(STANDALONE_DIR, prepared, config_name="visualize")
    return RolloutVizRunConfig.model_validate(materialize_standalone_plain(cfg))
