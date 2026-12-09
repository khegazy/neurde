# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
No module imports up the layers of ``neurde/``.

The layer table and the scan are in ``scripts/layering.py``. Run it to list the upward
imports.
"""

from __future__ import annotations

import ast

from scripts.layering import (
    ROOT,
    known_modules,
    layer_of,
    upward_imports,
    upward_imports_through_packages,
)
from tests.support.assertions import present


def test_a_module_does_not_import_up_the_layers() -> None:
    assert upward_imports() == {}, (
        "an import that points up the layers (scripts/layering.py)"
    )


def test_neurde_io_loads_nothing_above_its_layer_through_a_package_init() -> None:
    """
    ``neurde.io`` knows no solver.

    A re-export in a package ``__init__`` can load a
    module of a higher layer that the scan of the plain imports does not see.
    """
    assert upward_imports_through_packages("neurde.io") == {}, (
        "a module of neurde.io loads a module above its layer through a package "
        "__init__ (scripts/layering.py)"
    )


def test_neurde_io_names_no_module_of_the_solver_or_the_run() -> None:
    """
    The recorder and the writers take what they record as arguments.

    No module of
    ``neurde.io`` imports one that sits with the solver or above, not even for a type.
    """
    floor = present(layer_of("neurde.solver.base"))
    known = known_modules()
    named: dict[str, set[str]] = {}
    for path in sorted((ROOT / "neurde" / "io").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not (
                isinstance(node, ast.ImportFrom) and node.module and not node.level
            ):
                continue
            for alias in node.names:
                submodule = f"{node.module}.{alias.name}"
                target = submodule if submodule in known else node.module
                layer = layer_of(target)
                if layer is not None and layer >= floor:
                    named.setdefault(path.relative_to(ROOT).as_posix(), set()).add(
                        target
                    )

    assert named == {}, "a module of neurde.io imports the solver or the run"
