# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The documentation of ``configs/``: its README maps every group, and every preset says
what it is.

``configs/README.md`` is where a user learns which group holds what and how a run selects it,
so a group missing from it is a group nobody finds, and one it still names after the
directory is gone sends the reader to nothing. A preset opens with a comment because the
file is otherwise only keys: the comment is the one place that says what it is for.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from neurde.config.project import Project

README = Project.current().configs / "README.md"
PRESETS = sorted(Project.current().configs.rglob("*.yaml"))


def _groups() -> set[str]:
    """Every directory that holds presets, as ``a`` or ``a/b``; a group whose presets
    all sit one level down (``subgrid/``) is named by those."""
    return {
        str(path.parent.relative_to(Project.current().configs))
        for path in PRESETS
        if path.parent != Project.current().configs
    }


def test_every_group_of_presets_is_named_in_the_readme() -> None:
    text = README.read_text()
    missing = sorted(
        group
        for group in _groups()
        if not _recipes_of_a_task(group) and f"`{group}/`" not in text
    )

    assert not missing, f"configs/README.md does not name {missing}"


def _recipes_of_a_task(group: str) -> bool:
    """``task/<task>/`` holds the recipes of ``task/<task>.yaml``: the README names them
    through ``task/``."""
    head, _, tail = group.partition("/")
    return (
        head == "task"
        and bool(tail)
        and (Project.current().configs / f"{group}.yaml").is_file()
    )


def test_the_readme_names_no_group_that_is_not_there() -> None:
    groups = _groups() | {path.parent.name for path in PRESETS}
    groups |= {str(parent) for group in _groups() for parent in Path(group).parents}
    named = set(re.findall(r"^\| `([a-z_/]+)/`", README.read_text(), flags=re.M))

    assert not sorted(named - groups), "configs/README.md names a group that is gone"


@pytest.mark.parametrize(
    "preset",
    PRESETS,
    ids=[str(path.relative_to(Project.current().configs)) for path in PRESETS],
)
def test_a_preset_opens_with_a_comment_saying_what_it_is(preset: Path) -> None:
    first = preset.read_text().lstrip("\n").splitlines()[0]

    assert first.startswith("# "), "start the file with a comment: what it is"
