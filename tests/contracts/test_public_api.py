# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The public API (`neurde/public.py`) is what it says: each listed name resolves, the
project's own code and the tutorials import nothing of neurde's outside it, and the docs
page names every listed module."""

from __future__ import annotations

import ast
import importlib
import re
import subprocess
import sys

import neurde
import pytest
from neurde.public import PUBLIC_API
from tests.contracts.suite_scan import REPO_ROOT

PROJECT_TREES = ("simulations", "experiments", "campaigns", "configs", "models")
DOC_SUFFIXES = (".qmd", ".md")
DOCS_PAGE = REPO_ROOT / "docs" / "api" / "index.qmd"


def tracked(*paths: str) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", *paths],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.split()


def neurde_imports(source: str) -> set[tuple[str, str]]:
    """
    The ``(module, name)`` of every ``from neurde...

    import name`` in *source*.
    """
    return {
        (node.module, alias.name)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ImportFrom)
        and node.module
        and (node.module == "neurde" or node.module.startswith("neurde."))
        for alias in node.names
    }


def project_imports() -> dict[str, set[tuple[str, str]]]:
    """What the project's Python and the python code of its docs import from neurde."""
    found: dict[str, set[tuple[str, str]]] = {}
    for path in tracked(*PROJECT_TREES):
        if path.endswith(".py"):
            found[path] = neurde_imports((REPO_ROOT / path).read_text())
    for path in tracked("docs", "README.md"):
        if path.startswith("docs/notes") or not path.endswith(DOC_SUFFIXES):
            continue
        fence = (
            r"```(?:\{python\}[^\n]*|python)\n"
            if path.startswith(("docs/tutorials/", "docs/api/", "docs/walkthroughs/"))
            else r"```python\n"
        )
        blocks = re.findall(fence + "(.*?)```", (REPO_ROOT / path).read_text(), re.S)
        for block in blocks:
            try:
                found.setdefault(path, set()).update(neurde_imports(block))
            except SyntaxError:
                continue
    return found


def test_the_listing_is_sorted_and_without_repeats() -> None:
    assert list(PUBLIC_API) == sorted(PUBLIC_API)
    for module, names in PUBLIC_API.items():
        assert list(names) == sorted(set(names)), module


@pytest.mark.parametrize("module", PUBLIC_API)
def test_every_listed_name_resolves(module: str) -> None:
    imported = importlib.import_module(module)
    missing = [name for name in PUBLIC_API[module] if not hasattr(imported, name)]
    assert not missing, f"{module} no longer has {missing}: a breaking change"


FACADES = [module for module in PUBLIC_API if module.startswith("neurde.api.")]


@pytest.mark.parametrize("module", FACADES)
def test_a_facade_holds_what_the_listing_holds(module: str) -> None:
    imported = importlib.import_module(module)
    assert sorted(imported.__all__) == list(PUBLIC_API[module])


def test_every_module_of_the_api_package_is_listed() -> None:
    files = sorted((REPO_ROOT / "neurde" / "api").glob("[a-z]*.py"))
    assert [f"neurde.api.{path.stem}" for path in files] == FACADES


@pytest.mark.parametrize("module", FACADES)
def test_a_facade_imports_in_a_fresh_interpreter(module: str) -> None:
    """A facade imports alone: no other import has to come first to avoid a cycle."""
    run_cfg = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_cfg.returncode == 0, run_cfg.stderr[-600:]


def test_the_version_is_public() -> None:
    assert PUBLIC_API["neurde"].count("__version__") == 1
    assert neurde.__version__


def test_project_code_and_tutorials_import_only_the_public_api() -> None:
    offenders = sorted(
        f"{path}: from {module} import {name}"
        for path, imports in project_imports().items()
        for module, name in imports
        if name not in PUBLIC_API.get(module, ())
    )
    assert not offenders, (
        "These import a name that neurde/public.py does not list: list it (and add it to "
        "docs/api/index.qmd), or import something that is:\n  " + "\n  ".join(offenders)
    )


def test_the_docs_page_names_every_listed_module() -> None:
    page = DOCS_PAGE.read_text()
    unnamed = [module for module in PUBLIC_API if f"`{module}`" not in page]
    assert not unnamed, f"docs/api/index.qmd does not name {unnamed}"
