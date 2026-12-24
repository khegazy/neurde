# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define Project, the directory that a run reads its presets, models and cases from.

Neurde is code, and what a run is composed of is the user's. A **project** is a directory
with three trees, which Neurde reads and never ships:

- ``configs/``: the composable Hydra presets, rooted at ``configs/config.yaml``.
- ``models/``: complete learned parts, flat (``models/<name>.yaml``, ``model=<name>``).
- ``simulations/``: the cases. ``simulations/<group>/`` holds the cases of a group
  (``<case>.yaml``) and the Python that the group adds beside them. ``initialize.py``
  says how its cases paint an initial state and what tracks they drive. ``verify.py``
  says how its rollouts are scored. ``reference.py`` holds its analytic overlays. A case
  is named ``<group>/<case>``, and a group can nest (``a/b/<case>``).

This repository is itself a project, and ``neurde init <dir>`` makes another from it.

The plugin loader, the Hydra compose code, the initialization loader and the apps all
import this file. It is one place that finds the project root for every one of them.
"""

from __future__ import annotations

import os
import shutil
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import yaml

from neurde.utils.importlib import load_python_module

PROJECT_ENV = "NEURDE_PROJECT"
"""
The environment variable that names the project directory.

The apps set it for their subprocesses.
"""

ROOT_CONFIG = Path("configs") / "config.yaml"
"""What makes a directory a project: the Hydra root that its apps compose from."""


class ProjectNotFoundError(FileNotFoundError):
    """
    No directory with a ``configs/config.yaml``.

    A run reads its presets, models and cases from such a directory.
    """


@dataclass(frozen=True)
class Project:
    """
    A directory that holds the presets, models and cases of runs.

    Args:
        root: The project directory. :meth:`Project.at` resolves it to an absolute path.
    """

    # The project directory. `Project.at` makes it an absolute path.
    root: Path

    @property
    def configs(self) -> Path:
        """The composable Hydra presets, rooted at ``config.yaml``."""
        return self.root / "configs"

    @property
    def models(self) -> Path:
        """
        The complete learned parts, flat: ``<name>.yaml``.

        A run chooses one with ``model=<name>``.
        """
        return self.root / "models"

    @property
    def simulations(self) -> Path:
        """The case groups: ``<group>/<case>.yaml`` and the modules of the group."""
        return self.root / "simulations"

    @property
    def plugins(self) -> list[str]:
        """
        The modules that ``plugins:`` of ``configs/config.yaml`` names.

        They are what the project registers with Neurde (see
        :mod:`neurde.config.plugins`). The property reads them from the file and not from
        the composed config, because Neurde imports them before it composes anything.
        """
        root_config = yaml.safe_load((self.root / ROOT_CONFIG).read_text())
        return list(root_config.get("plugins") or [])

    def add_to_path(self) -> None:
        """
        Put the project root on ``sys.path``.

        The modules of a project import one another (``simulations.<group>.<module>``),
        and Neurde imports its plugins by name. The method adds the root once.
        """
        root = str(self.root)
        if root not in sys.path:
            sys.path.insert(0, root)

    @classmethod
    def at(cls, root: Path | str) -> Project:
        """
        Return the project in a directory.

        Args:
            root: The directory. It must hold ``configs/config.yaml``. A leading ``~``
                expands.

        Returns:
            The project, with ``root`` resolved to an absolute path.

        Raises:
            ProjectNotFoundError: If ``root`` holds no ``configs/config.yaml``.
        """
        root = Path(root).expanduser().resolve()
        if not (root / ROOT_CONFIG).is_file():
            raise ProjectNotFoundError(
                f"{root} is not a neurde project: it has no {ROOT_CONFIG}. "
                "`neurde init <dir>` makes one."
            )
        return cls(root)

    @classmethod
    def current(cls) -> Project:
        """
        Return the project of this process.

        The project is ``$NEURDE_PROJECT`` when that is set. Otherwise it is the nearest
        directory at or above the working directory that holds ``configs/config.yaml``.
        A set ``$NEURDE_PROJECT`` that is not a project raises the error of
        :meth:`Project.at`.

        Returns:
            The project.

        Raises:
            ProjectNotFoundError: If ``$NEURDE_PROJECT`` is not set and no directory at
                or above the working directory holds ``configs/config.yaml``.
        """
        named = os.environ.get(PROJECT_ENV)
        if named:
            return cls.at(named)
        start = Path.cwd().resolve()
        for directory in (start, *start.parents):
            if (directory / ROOT_CONFIG).is_file():
                return cls(directory)
        raise ProjectNotFoundError(
            f"no neurde project: there is no {ROOT_CONFIG} in {start} or above, and "
            f"${PROJECT_ENV} is not set. Run from a project, set ${PROJECT_ENV}, or "
            "make one with `neurde init <dir>`."
        )


TREES = ("configs", "models", "simulations")
"""The directories of a project."""

PROJECT_GITIGNORE = "outputs/\ndatasets/\nwandb/\nmlruns/\n__pycache__/\n"
"""The ignore patterns for what runs write beside a project, and for Python caches."""


def reference_project() -> Path:
    """
    Return the project that ``neurde init`` copies.

    It is the project that a wheel bundles as ``neurde/template/``. Without that, it is
    the checkout that Neurde runs from (this repository).

    Returns:
        The directory of the reference project.

    Raises:
        ProjectNotFoundError: If neither the bundled copy nor a checkout holds
            ``configs/config.yaml``.
    """
    bundled = Path(__file__).resolve().parents[1] / "template"
    checkout = Path(__file__).resolve().parents[2]
    for candidate in (bundled, checkout):
        if (candidate / ROOT_CONFIG).is_file():
            return candidate
    raise ProjectNotFoundError(
        "this neurde install carries no reference project to copy: neither "
        f"{bundled} nor a checkout at {checkout} has a {ROOT_CONFIG}"
    )


def init_project(directory: Path | str) -> Project:
    """
    Make a directory a project.

    The project is a copy of the reference presets, models and cases, which are the
    user's from then on. The copy leaves out ``__pycache__``, ``*.pyc`` and
    ``preprocessing``. The function also writes a ``.gitignore``
    (:data:`PROJECT_GITIGNORE`). Nothing already there is overwritten.

    Args:
        directory: The new project directory. It must be missing or empty.

    Returns:
        The new project.

    Raises:
        FileExistsError: If ``directory`` exists and is not empty.
    """
    directory = Path(directory).expanduser().resolve()
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(
            f"{directory} is not empty; neurde init would overwrite it"
        )
    source = reference_project()
    for tree in TREES:
        shutil.copytree(
            source / tree,
            directory / tree,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "preprocessing"),
        )
    (directory / ".gitignore").write_text(PROJECT_GITIGNORE)
    return Project.at(directory)


def case_group(simulation_name: str) -> str:
    """
    Return the group of a case.

    Args:
        simulation_name: The case, as ``<group>/<case>``. The group may nest.

    Returns:
        Everything before the last ``/``.

    Raises:
        ValueError: If ``simulation_name`` has no ``/``.
    """
    group, separator, _ = simulation_name.rpartition("/")
    if not separator:
        raise ValueError(
            f"simulation_name must have at least group/case, got {simulation_name!r}"
        )
    return group


def group_module_path(group: str, name: str) -> Path | None:
    """
    Return the path of a module of a group in the current project.

    Args:
        group: The case group. A nested group is written ``a/b``.
        name: The module name, without ``.py``.

    Returns:
        ``simulations/<group>/<name>.py`` of the current project, or ``None`` when the
        group has no such module.
    """
    path = Project.current().simulations.joinpath(*group.split("/"), f"{name}.py")
    return path if path.is_file() else None


def load_group_module(group: str, name: str) -> types.ModuleType:
    """
    Load a module of a group of the current project, once.

    The project root goes on ``sys.path`` first. The modules of a group import one
    another and their siblings as ``simulations.<group>.<module>``.

    Args:
        group: The case group. A nested group is written ``a/b``.
        name: The module name, without ``.py``.

    Returns:
        The module ``simulations/<group>/<name>.py``.

    Raises:
        FileNotFoundError: If the group has no such module.
    """
    path = group_module_path(group, name)
    if path is None:
        raise FileNotFoundError(
            f"simulations/{group} has no {name}.py in {Project.current().root}"
        )
    Project.current().add_to_path()
    return load_python_module(path, module_name_prefix="neurde_simulation", cache=True)
