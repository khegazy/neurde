# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Every field of a configuration model has a comment that says what it controls.

``docs/contributing/writing.qmd`` ("Configuration models") asks for a comment above each
field. The comment adds what the name and the annotation do not say: the unit, the
shape, the valid range, what ``None`` means, or who owns the object. A linter cannot
judge that content. This test checks that the comment exists, so that a new field cannot
arrive with none. A dataclass documents its fields under ``Args:``, so the test skips a
class with a decorator.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests.contracts.suite_scan import REPO_ROOT

CONFIG_ROOT = REPO_ROOT / "neurde" / "config"


def _fields_without_a_comment(path: Path) -> list[str]:
    source = path.read_text()
    lines = source.splitlines()
    missing = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.ClassDef) or node.decorator_list:
            continue
        for index, statement in enumerate(node.body):
            if not (
                isinstance(statement, ast.AnnAssign)
                and isinstance(statement.target, ast.Name)
                and statement.target.id != "model_config"
            ):
                continue
            following = node.body[index + 1] if index + 1 < len(node.body) else None
            has_docstring = (
                isinstance(following, ast.Expr)
                and isinstance(following.value, ast.Constant)
                and isinstance(following.value.value, str)
            )
            has_comment = lines[statement.lineno - 2].strip().startswith("#")
            if not (has_docstring or has_comment):
                missing.append(f"{node.name}.{statement.target.id}")
    return missing


def test_every_config_field_has_a_comment() -> None:
    missing = {}
    for path in sorted(CONFIG_ROOT.rglob("*.py")):
        fields = _fields_without_a_comment(path)
        if fields:
            missing[path.relative_to(REPO_ROOT).as_posix()] = fields

    assert missing == {}, (
        "a configuration model documents each field with a comment above it that "
        "says the unit, the range, what None means or who owns the object"
    )
