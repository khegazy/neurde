# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The composition of a case-less app config, from a directory.

``compose_in_dir`` composes a config from a directory and reuses an open Hydra session.
``materialize_standalone_plain`` returns the validated plain dict of a config with no
case.

This file is separate from ``compose.py`` because the case-less apps ``visualize`` and
``analyze_periodic_flow`` use it, and ``compose.py`` calls ``compose_in_dir``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from neurde.config.plain import to_plain_dict
from neurde.config.task_models import parse_task_config
from neurde.runtime.hydra.paths import ensure_hydra_env


def compose_in_dir(
    config_dir: Path, overrides: Sequence[str], *, config_name: str | None = "config"
) -> DictConfig:
    """
    Compose a config from a config directory.

    An app under ``@hydra.main`` already has a Hydra session open and composes inside
    it. A second ``initialize_config_dir`` would raise, so the function makes one only
    when there is none.

    Args:
        config_dir: The directory that holds the config files.
        overrides: Hydra override strings, as on the command line.
        config_name: Name of the root config file, without the ``.yaml`` suffix. ``None``
            composes the groups that *overrides* add (``+group=option``) and nothing else.

    Returns:
        The composed config.
    """
    ensure_hydra_env()
    if GlobalHydra.instance().is_initialized():
        return compose(config_name=config_name, overrides=list(overrides))
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        return compose(config_name=config_name, overrides=list(overrides))


def materialize_standalone_plain(cfg: DictConfig) -> dict[str, Any]:
    """
    Return the plain mapping of a standalone-app config, one with no physics case.

    A config with a ``paths`` block gets ``paths.run_dir`` set to the output directory
    of the running Hydra job, else the value in the config, else the working directory.
    The function writes it back into ``cfg``. A config with no ``paths`` block stays as
    it is. The function validates the task section, and a validation error passes
    through.

    Args:
        cfg: The composed standalone config. The function updates ``paths.run_dir`` in
            it when the config has a ``paths`` block.

    Returns:
        The config as plain Python containers.
    """
    if "paths" in cfg:
        try:
            run_dir = HydraConfig.get().runtime.output_dir
        except ValueError:
            run_dir = OmegaConf.select(cfg, "paths.run_dir")
        if run_dir is None:
            run_dir = Path.cwd()
        OmegaConf.update(cfg, "paths.run_dir", str(run_dir), merge=True)
    plain = to_plain_dict(cfg)
    parse_task_config(plain["task"])
    return plain
