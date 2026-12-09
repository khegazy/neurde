# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Build hook that ships the reference project in the wheel as ``neurde/template/``.

Setuptools reads a custom build command from ``setup.py`` and not from
``pyproject.toml``. The command copies ``configs/``, ``models/`` and ``simulations/``
into the wheel. ``neurde init <dir>`` copies that template. A run never reads it as a
project root (:mod:`neurde.config.project`). The repository keeps the three trees where
they are.
"""

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

TEMPLATE_TREES = ("configs", "models", "simulations")
NOT_IN_A_TEMPLATE = shutil.ignore_patterns("__pycache__", "*.pyc", "preprocessing")
"""Caches, and the grids a machine derived for its own runs."""


class BuildPy(build_py):
    """The ``build_py`` command that copies the template trees into the build."""

    def run(self) -> None:
        """
        Build the package, then copy the template trees into the build.

        The copy leaves out ``NOT_IN_A_TEMPLATE``. It merges into a template directory
        that exists.
        """
        super().run()
        template = Path(self.build_lib) / "neurde" / "template"
        for tree in TEMPLATE_TREES:
            shutil.copytree(
                Path(__file__).parent / tree,
                template / tree,
                ignore=NOT_IN_A_TEMPLATE,
                dirs_exist_ok=True,
            )


setup(cmdclass={"build_py": BuildPy})
