# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Projects to run in, made in a temporary directory."""

from __future__ import annotations

import shutil
from pathlib import Path

from neurde.config.project import Project


def make_project(root: Path) -> Path:
    """The smallest directory that is a project: a root config."""
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "config.yaml").write_text("defaults: []\n")
    return root


def copy_of_the_repository(root: Path) -> Path:
    """A project with everything this repository has, somewhere else."""
    repo = Project.current()
    for tree in (repo.configs, repo.models, repo.simulations):
        shutil.copytree(
            tree, root / tree.name, ignore=shutil.ignore_patterns("__pycache__")
        )
    return root
