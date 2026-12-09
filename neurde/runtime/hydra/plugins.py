# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
``require_project_plugins``, the refusal of a ``plugins=[...]`` override.

Neurde reads ``plugins:`` from ``configs/config.yaml`` before it composes anything, so an
override cannot change what is imported.

This file is separate from ``compose.py`` and ``app.py`` because both refuse the override
and neither may import the other.
"""

from __future__ import annotations

from omegaconf import DictConfig, OmegaConf

from neurde.config.project import Project


def require_project_plugins(cfg: DictConfig, project: Project) -> None:
    """
    Refuse a composed root config whose ``plugins`` is not the one of the project file.

    Args:
        cfg: The composed root config (``config_name="config"``).
        project: The project whose ``configs/config.yaml`` names the plugins.

    Raises:
        ValueError: If ``plugins`` differs from the file, which an override did.
    """
    if OmegaConf.select(cfg, "plugins") != project.plugins:
        raise ValueError(
            "plugins is read from configs/config.yaml before anything is composed: "
            "edit the file, an override has no effect"
        )


__all__ = ["require_project_plugins"]
