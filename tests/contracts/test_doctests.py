# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The examples in the docstrings of the public API run, and they use only that API.

An ``Examples:`` section is code that a reader copies, so it must keep working. The test
runs every example of a name in ``neurde/public.py`` with an empty namespace: an example
imports what it uses, as a reader's script does. It also holds each example to the public
names, and it fails on an example that nothing runs, that is, one in the docstring of a
name that is not listed.

The checks are here, not in a global ``--doctest-modules``, because the suite imports with
``--import-mode=importlib`` and collects from ``tests/``.
"""

from __future__ import annotations

import ast
import doctest
import importlib
import inspect
from collections.abc import Callable, Iterator
from pathlib import Path

import neurde
import pytest
from neurde.public import PUBLIC_API
from tests.contracts.test_public_api import neurde_imports

SOURCE_ROOT = Path(neurde.__file__).parent
REPO_ROOT = SOURCE_ROOT.parent
FLAGS = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE


def public_names() -> dict[str, Callable[..., object]]:
    """Map the dotted path of each listed name that has a docstring to its object."""
    found = {}
    for module, names in PUBLIC_API.items():
        imported = importlib.import_module(module)
        for name in names:
            value = getattr(imported, name)
            if inspect.isclass(value) or inspect.isroutine(inspect.unwrap(value)):
                found[f"{module}.{name}"] = value
    return found


def doctests_of(path: str, value: Callable[..., object]) -> list[doctest.DocTest]:
    """Find the examples of a name and of its methods, in an empty namespace."""
    owner = inspect.getmodule(inspect.unwrap(value))
    return doctest.DocTestFinder(exclude_empty=True).find(
        value, path, module=owner, globs={}
    )


EXAMPLES = {
    path: tests
    for path, value in public_names().items()
    if (tests := [t for t in doctests_of(path, value) if t.examples])
}


def docstring_owners(tree: ast.Module) -> Iterator[tuple[str, str]]:
    """Yield the qualified name and the text of each docstring in a module."""

    def walk(node: ast.AST, prefix: str) -> Iterator[tuple[str, str]]:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                name = f"{prefix}{child.name}"
                text = ast.get_docstring(child, clean=False)
                if text:
                    yield name, text
                yield from walk(child, f"{name}.")

    text = ast.get_docstring(tree, clean=False)
    if text:
        yield "", text
    yield from walk(tree, "")


def test_some_public_name_has_an_example() -> None:
    assert EXAMPLES, "no listed name has an Examples: section, so nothing is checked"


@pytest.mark.parametrize("path", EXAMPLES)
def test_the_examples_of_a_public_name_run(path: str) -> None:
    runner = doctest.DocTestRunner(optionflags=FLAGS)
    report: list[str] = []
    for test in EXAMPLES[path]:
        runner.run(test, out=report.append)
    assert runner.failures == 0, "".join(report)


@pytest.mark.parametrize("path", EXAMPLES)
def test_the_examples_of_a_public_name_import_only_the_public_api(path: str) -> None:
    offenders = sorted(
        f"{test.name}: from {module} import {name}"
        for test in EXAMPLES[path]
        for example in test.examples
        for module, name in neurde_imports(example.source)
        if name not in PUBLIC_API.get(module, ())
    )
    assert not offenders, "\n".join(offenders)


def test_every_example_in_the_source_belongs_to_a_public_name() -> None:
    targets = [inspect.unwrap(value) for value in public_names().values()]
    covered = {
        (
            Path(inspect.getsourcefile(target) or "").relative_to(REPO_ROOT),
            target.__qualname__,
        )
        for target in targets
    }
    unrun = []
    for source in sorted(SOURCE_ROOT.rglob("*.py")):
        path = source.relative_to(REPO_ROOT)
        for name, text in docstring_owners(ast.parse(source.read_text())):
            if ">>>" not in text:
                continue
            if not any(
                path == file and (name == top or name.startswith(f"{top}."))
                for file, top in covered
            ):
                unrun.append(f"{path}:{name or '<module>'}")
    assert not unrun, (
        "These docstrings have examples that no test runs. List the name in "
        "neurde/public.py, or remove the example:\n  " + "\n  ".join(unrun)
    )
