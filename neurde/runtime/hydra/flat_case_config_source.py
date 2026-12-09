# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hydra config sources that serve the ``case`` and ``model`` groups from flat directories.

:class:`FlatCaseConfigSource` maps ``case/<group>/<id>`` to
``simulations/<group>/<id>.yaml``. :class:`FlatModelConfigSource` maps ``model/<name>``
to ``models/<name>.yaml``. Without them, Hydra expects a nested group directory
(``case/``, ``model/``) under each search path. The ``neurde-simulations://`` and
``neurde-models://`` schemes keep the layout flat.

``paths.py`` imports this file inside ``ensure_hydra_env``, and ``configs/config.yaml``
names its schemes. It is separate from ``paths.py`` so that ``paths.py`` does not import
the Hydra plugin machinery when it loads.
"""

from __future__ import annotations

import builtins
import os
from pathlib import Path

from hydra.core.object_type import ObjectType
from hydra.core.plugins import Plugins
from hydra.plugins.config_source import ConfigLoadError, ConfigResult, ConfigSource
from omegaconf import OmegaConf

_REGISTERED = False


class FlatGroupConfigSource(ConfigSource):
    """
    A Hydra config source that resolves one group against a flat directory tree.

    A subclass sets ``group`` and ``scheme_name``.

    Args:
        provider: The Hydra provider name of the search path.
        path: The directory of the tree. The constructor adds the ``scheme_name`` scheme
            when the path has none.

    Attributes:
        group: The Hydra group that the source serves.
        scheme_name: The URL scheme of the search path.
    """

    group: str
    scheme_name: str

    def __init__(self, provider: str, path: str) -> None:
        if "://" not in path:
            path = f"{self.scheme()}://{path}"
        super().__init__(provider=provider, path=path)

    @classmethod
    def scheme(cls) -> str:
        """
        Name the URL scheme of the source.

        Returns:
            The ``scheme_name`` of the class.
        """
        return cls.scheme_name

    def _relative_case_path(self, config_path: str) -> str:
        if config_path == self.group:
            return ""
        prefix = f"{self.group}/"
        if config_path.startswith(prefix):
            return config_path[len(prefix) :]
        return config_path

    def _full_path(self, config_path: str, *, as_yaml: bool) -> Path:
        rel = self._relative_case_path(config_path)
        if as_yaml and rel and not rel.endswith((".yaml", ".yml")):
            rel = f"{rel}.yaml"
        return Path(self.path) / rel.replace("/", os.sep)

    def load_config(self, config_path: str) -> ConfigResult:
        """
        Load one config file of the group.

        Args:
            config_path: The Hydra path of the config. A leading ``<group>/`` is dropped
                and ``.yaml`` is added when missing.

        Returns:
            The config, its path, its provider and the header of the file.

        Raises:
            ConfigLoadError: If the file does not exist.
        """
        full_path = self._full_path(config_path, as_yaml=True).resolve()
        if not full_path.is_file():
            raise ConfigLoadError(f"Config not found: {full_path}")
        with full_path.open(encoding="utf-8") as handle:
            header_text = handle.read(512)
            header = ConfigSource._get_header_dict(header_text)
            handle.seek(0)
            cfg = OmegaConf.load(handle)
        return ConfigResult(
            config=cfg,
            path=f"{self.scheme()}://{self.path}",
            provider=self.provider,
            header=header,
        )

    def available(self) -> bool:
        """
        Tell whether the directory of the source exists.

        Returns:
            True if the directory exists.
        """
        return Path(self.path).is_dir()

    def is_group(self, config_path: str) -> bool:
        """
        Tell whether a Hydra path names a directory of the tree.

        Args:
            config_path: The Hydra path to test.

        Returns:
            True if the path is a directory and not a config file.
        """
        if self.is_config(config_path):
            return False
        full_path = self._full_path(config_path, as_yaml=False)
        return full_path.is_dir()

    def is_config(self, config_path: str) -> bool:
        """
        Tell whether a Hydra path names a config file of the tree.

        Args:
            config_path: The Hydra path to test.

        Returns:
            True if the YAML file exists.
        """
        return self._full_path(config_path, as_yaml=True).is_file()

    def list(
        self, config_path: str, results_filter: ObjectType | None = None
    ) -> builtins.list[str]:
        """
        List the groups and configs under a Hydra path.

        Args:
            config_path: The Hydra path of a directory of the tree.
            results_filter: Hydra's filter on the kind of entry to return, or ``None``.

        Returns:
            The sorted Hydra paths of the entries. The list is empty if the directory
            does not exist.
        """
        files: list[str] = []
        rel = self._relative_case_path(config_path)
        full_path = (
            Path(self.path) / rel.replace("/", os.sep) if rel else Path(self.path)
        )
        if not full_path.is_dir():
            return files
        if config_path in ("", self.group):
            prefix = self.group
        else:
            prefix = config_path
        for entry in sorted(full_path.iterdir()):
            hydra_path = f"{prefix}/{entry.name}"
            self._list_add_result(
                files=files,
                file_path=hydra_path,
                file_name=entry.name,
                results_filter=results_filter,
            )
        return sorted(set(files))


class FlatCaseConfigSource(FlatGroupConfigSource):
    """The ``case`` group against a flat ``simulations/`` tree."""

    group = "case"
    scheme_name = "neurde-simulations"


class FlatModelConfigSource(FlatGroupConfigSource):
    """The ``model`` group against a flat ``models/`` tree."""

    group = "model"
    scheme_name = "neurde-models"


def register_flat_case_config_source() -> None:
    """Register the flat sources once, before Hydra initializes."""
    global _REGISTERED
    if _REGISTERED:
        return
    Plugins.instance().register(FlatCaseConfigSource)
    Plugins.instance().register(FlatModelConfigSource)
    _REGISTERED = True
