# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
``hydra_app``, the decorator that makes a task the ``main`` of a Hydra app.

The app roots in the current project's ``configs/`` directory. The decorator resolves
the project when ``main`` runs.

This file is separate from ``paths.py``. The ten apps under ``neurde.apps`` share the one
decorator, which resolves the project when ``main`` runs and not at import.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import hydra
from omegaconf import DictConfig

from neurde.runtime.hydra.paths import ensure_hydra_env
from neurde.runtime.hydra.plugins import require_project_plugins

type AppTask = Callable[[DictConfig], None]


def hydra_app(
    config_name: str = "config", *, subdir: str | None = None
) -> Callable[[AppTask], Callable[[], None]]:
    """
    Make a task the ``main`` of a Hydra app rooted in the project's ``configs/``.

    A standalone app roots in ``configs/<subdir>/``. The project is resolved when
    ``main`` is called, not when the app is imported. An app run outside a project says
    so. A path fixed at import would have been the repository's. An app rooted in
    ``configs/`` refuses a ``plugins=[...]`` override, as the composition does
    (:func:`~neurde.runtime.hydra.plugins.require_project_plugins`). The ``main`` that
    the decorator returns carries the docstring of the task.

    Args:
        config_name: Name of the root config file in the config directory, without the
            ``.yaml`` suffix.
        subdir: Subdirectory of ``configs/`` that roots a standalone app, or ``None`` to
            root in ``configs/``.

    Returns:
        A decorator. It takes a task that receives the composed config and returns a
        ``main`` with no arguments.
    """
    roots_in_project = config_name == "config" and subdir is None

    def decorate(task: AppTask) -> Callable[[], None]:
        def main() -> None:
            project = ensure_hydra_env()
            config_dir = project.configs
            if subdir is not None:
                config_dir = config_dir / subdir

            @functools.wraps(task)
            def checked(cfg: DictConfig) -> None:
                if roots_in_project:
                    require_project_plugins(cfg, project)
                task(cfg)

            hydra.main(
                version_base="1.3", config_path=str(config_dir), config_name=config_name
            )(checked)()

        main.__doc__ = task.__doc__
        return main

    return decorate
