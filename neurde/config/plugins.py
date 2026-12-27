# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Load the plugins: the modules that register what is not built into Neurde.

Every registry (physics, solvers, closures, collisions, forcing laws, calculators) is
filled by ``@register_*`` decorators that run when their module is imported. The
``plugins.py`` of each package imports the modules of Neurde. A registry is full by one
of two rules:

- The package ends its ``__init__.py`` with ``from <package> import plugins``, so the
  registry is full once any module of the package is imported. Surrogate models,
  sensors, equilibria and their methods, collisions and eddy and
  effective-viscosity closures follow this rule.
- The registry fills at the first lookup that needs it (``get_solver_class``,
  ``get_physics_class``, ``forcing_law_class``, ``finite_volume_face``,
  ``metric_term_registration``, ``normalization_class``), which calls :func:`ensure_package_plugins`. A package
  that modules below it import cannot import its implementations when it is imported,
  because they import those modules in turn. The solver, physics, forcing and the finite-volume
  boundary packages, the metric terms and the normalization schemes follow this rule. Call
  :func:`ensure_package_plugins` with the package name before reading one of them
  directly.

The modules that are not Neurde's come from two places:

- The ``neurde.plugins`` entry-point group of an installed package. Its entries are
  modules (``[project.entry-points."neurde.plugins"]`` with
  ``my_physics = "my_package.neurde_plugin"``).
- The ``plugins:`` list of the ``configs/config.yaml`` of the project. Its entries are
  modules that are importable from the project root.

An imported module has registered what it registers, and nothing else is asked of it.
Both places load once, on the first lookup in any registry, after the modules of Neurde.

The registries of every package call this file, so it sits in the config layer and
imports no registry. The name ``plugins.py`` is a convention that each package follows.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterable
from functools import cache
from importlib.metadata import entry_points
from pathlib import Path

from neurde.config.project import Project, ProjectNotFoundError
from neurde.utils.importlib import call_once

PLUGIN_GROUP = "neurde.plugins"
"""The entry-point group of installed plugins."""


def ensure_package_plugins(package: str) -> None:
    """
    Import the plugins of a package, then the plugins that are not Neurde's.

    A package that registers implementations with ``@register_*`` in a sibling
    ``plugins`` module calls this function from its factory entry points. The
    ``plugins`` module of the package loads once.

    Args:
        package: The dotted name of the package whose ``plugins`` module registers its
            implementations.
    """

    def import_package_plugins() -> None:
        importlib.import_module(".plugins", package)

    call_once(f"package_plugins:{package}", import_package_plugins)
    load_external_plugins()


def unknown_tag_message(kind: str, tag: object, registered: Iterable[str]) -> str:
    """
    Build the sentence that refuses a tag that no class is registered under.

    Every lookup of a registry by name ends in this sentence, so that a plugin author
    reads one answer: what is registered, and where an implementation of their own
    registers from.

    Args:
        kind: What the tag names, such as ``solver type`` or ``eddy closure``.
        tag: The tag that no class answers to.
        registered: The tags that are registered.

    Returns:
        The message. It names the tag, lists the registered tags and says that a module
        registers when an installed package names it in the ``neurde.plugins`` entry
        point group or the ``plugins:`` list of the project's ``configs/config.yaml``
        imports it.
    """
    return (
        f"Unknown {kind} {tag!r}; the registered ones are {sorted(registered)}. "
        "An implementation that is not Neurde's registers when its module is imported: "
        f"an installed package names the module in the {PLUGIN_GROUP!r} entry-point "
        "group, or the project lists it under `plugins:` in configs/config.yaml (see "
        "neurde/config/plugins.py)."
    )


def load_external_plugins() -> None:
    """
    Import the entry-point plugins and those of the current project.

    A library user can have no project. Then only the entry-point plugins load.
    """
    try:
        root = Project.current().root
    except ProjectNotFoundError:
        root = None
    load_plugins_of(root)


@cache
def load_plugins_of(project_root: Path | None) -> None:
    """
    Import the entry-point plugins and the ``plugins:`` of the project at a root.

    Each load runs once for each root. A module that is imported is not run again. So a
    plugin that looks something up as it is imported does not start a second load of
    itself. A plugin that fails to import is not cached, so the next lookup tries again.

    Args:
        project_root: The root of the project, or ``None`` for no project. ``None``
            loads the entry-point plugins only.

    Raises:
        ImportError: If an entry-point plugin or a plugin of the project fails to
            import. The message names the plugin.
    """
    for entry in entry_points(group=PLUGIN_GROUP):
        try:
            entry.load()
        except Exception as error:
            owner = entry.dist.name if entry.dist else "an installed package"
            raise ImportError(
                f"neurde plugin {entry.name!r} ({entry.value}) of {owner} "
                f"failed to import: {error}"
            ) from error
    if project_root is None:
        return
    project = Project.at(project_root)
    project.add_to_path()
    for module in project.plugins:
        try:
            importlib.import_module(module)
        except Exception as error:
            raise ImportError(
                f"plugin {module!r} of the project {project.root} (`plugins:` in "
                f"{project.configs / 'config.yaml'}) failed to import: {error}"
            ) from error
