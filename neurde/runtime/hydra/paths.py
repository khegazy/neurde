# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
``ensure_hydra_env``, which resolves the current project before Hydra initializes.

It publishes the project as the ``NEURDE_*`` environment variables that ``config.yaml``
reads to build the search paths of the cases and models. It registers the flat config
sources.

This file is separate from ``app.py`` because standalone composition, campaign
launchers, scripts and tests call it without a Hydra app.
"""

from __future__ import annotations

import os

from neurde.config.project import PROJECT_ENV, Project


def ensure_hydra_env() -> Project:
    """
    Resolve the project and publish it in the environment before Hydra initializes.

    The function sets ``NEURDE_PROJECT``, ``NEURDE_CONFIGS_DIR``,
    ``NEURDE_SIMULATIONS_DIR`` and ``NEURDE_MODELS_DIR``, then registers the flat case and
    model config sources. The config files read the environment, as in
    ``${oc.env:NEURDE_SIMULATIONS_DIR}``. A subprocess of the app inherits it. A Slurm
    submission and a launched trial are such subprocesses.

    Returns:
        The current project.
    """
    from neurde.runtime.hydra.flat_case_config_source import (
        register_flat_case_config_source,
    )

    project = Project.current()
    os.environ[PROJECT_ENV] = str(project.root)
    os.environ["NEURDE_CONFIGS_DIR"] = str(project.configs)
    os.environ["NEURDE_SIMULATIONS_DIR"] = str(project.simulations)
    os.environ["NEURDE_MODELS_DIR"] = str(project.models)
    register_flat_case_config_source()
    return project


__all__ = ["ensure_hydra_env"]
