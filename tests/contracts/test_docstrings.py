# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A module opens with a header, and a name without a leading underscore documents its
parameters.

The rules are in ``docs/contributing/writing.qmd``. Ruff checks the format and, for a
docstring of more than one line, the ``Returns:``, ``Yields:`` and ``Raises:`` sections.
This test checks what ruff does not: a module header has a second paragraph that says why
the file exists, and a name without a leading underscore has an ``Args:`` section that
names each parameter in signature order and a ``Returns:`` or ``Yields:`` section when it
returns a value, whatever the length of its docstring.

The rules hold for ``neurde/``, ``simulations/``, ``mesh_editor/``, ``scripts/`` and
``experiments/``. Tests are exempt.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import neurde

SOURCE_ROOT = Path(neurde.__file__).parent
REPO_ROOT = SOURCE_ROOT.parent
DOCUMENTED_TREES = ("neurde", "simulations", "mesh_editor", "scripts", "experiments")

# A decorator after which the framework, not the author, sets the parameters or the
# behaviour: the docstring of the base class or of the framework documents them.
HOOKS = {
    "property",
    "cached_property",
    "setter",
    "getter",
    "deleter",
    "override",
    "overload",
    "field_validator",
    "model_validator",
    "validator",
    "computed_field",
}
ARGS_SECTION = re.compile(r"^(?P<indent> *)Args:\s*$")
OUTPUT_SECTION = re.compile(r"^ *(Returns|Yields):\s*$", re.MULTILINE)
ENTRY = re.compile(r"^(?P<name>\*{0,2}\w+)(?: \([^)]*\))?:")


def decorator_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """
    Name the decorators of a function by the last part of their dotted path.

    Args:
        node: The function definition.

    Returns:
        The names, for example ``{"override"}`` for ``@typing.override``.
    """
    names = set()
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(target, ast.Attribute):
            names.add(target.attr)
        elif isinstance(target, ast.Name):
            names.add(target.id)
    return names


def signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """
    List the parameters a docstring documents, in signature order.

    Args:
        node: The function definition.

    Returns:
        The names as written in an ``Args:`` entry: ``*args`` and ``**kwargs`` keep
        their stars, and ``self`` and ``cls`` are left out.
    """
    args = node.args
    names = [a.arg for a in (*args.posonlyargs, *args.args)]
    if (
        names
        and names[0] in ("self", "cls")
        and "staticmethod" not in decorator_names(node)
    ):
        names = names[1:]
    if args.vararg:
        names.append(f"*{args.vararg.arg}")
    names += [a.arg for a in args.kwonlyargs]
    if args.kwarg:
        names.append(f"**{args.kwarg.arg}")
    return names


def documented(docstring: str) -> list[str]:
    """
    List the parameter names that the ``Args:`` section of a docstring documents.

    Args:
        docstring: The cleaned docstring (``ast.get_docstring``).

    Returns:
        The names in the order of the section, or an empty list when there is no section.
    """
    lines = docstring.splitlines()
    for start, line in enumerate(lines):
        header = ARGS_SECTION.match(line)
        if header:
            break
    else:
        return []
    section = len(header["indent"])
    entry_indent = None
    names = []
    for line in lines[start + 1 :]:
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if indent <= section:
            break
        entry_indent = indent if entry_indent is None else min(entry_indent, indent)
        if indent == entry_indent and (entry := ENTRY.match(line.strip())):
            names.append(entry["name"])
    return names


def produces_value(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """
    Tell whether a function returns a value or yields one.

    Args:
        node: The function definition.

    Returns:
        False when the return annotation is ``None``, ``NoReturn`` or ``Never``, or is
        missing (the ``ANN`` rules ask for it).
    """
    result = node.returns
    if result is None:
        return False
    if isinstance(result, ast.Constant) and result.value is None:
        return False
    return not (isinstance(result, ast.Name) and result.id in ("NoReturn", "Never"))


def interfaces(body: list[ast.stmt]) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    """
    Collect the functions and methods of a module that other modules can import.

    Args:
        body: The statements of a module, or of a class when recursing.

    Returns:
        Each function or method with no leading underscore, in a class with none.
        A function nested in another function is local and is left out.
    """
    found = []
    for node in body:
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            found += interfaces(node.body)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            if not node.name.startswith("_") and not HOOKS & decorator_names(node):
                found.append(node)
    return found


def module_paths() -> list[Path]:
    """
    List the modules that must meet the rules.

    Returns:
        The paths of the modules of the documented trees, sorted. A ``__pycache__`` and a
        ``temp`` directory (untracked scratch) hold none.
    """
    return [
        path
        for tree in DOCUMENTED_TREES
        for path in sorted((REPO_ROOT / tree).rglob("*.py"))
        if not {"__pycache__", "temp"} & set(path.relative_to(REPO_ROOT).parts)
    ]


def test_a_module_header_says_what_the_file_is_and_why_it_exists() -> None:
    missing = []
    for path in module_paths():
        docstring = ast.get_docstring(ast.parse(path.read_text()))
        paragraphs = [p for p in (docstring or "").split("\n\n") if p.strip()]
        need = 1 if path.name == "__init__.py" else 2
        if len(paragraphs) < need:
            missing.append(path.relative_to(REPO_ROOT).as_posix())

    assert missing == [], (
        "a module header has a summary and a second paragraph that says why the file "
        "is separate (docs/contributing/writing.qmd)"
    )


def test_a_function_without_a_leading_underscore_documents_its_parameters() -> None:
    wrong = []
    for path in module_paths():
        for node in interfaces(ast.parse(path.read_text()).body):
            expected = signature(node)
            if expected and documented(ast.get_docstring(node) or "") != expected:
                wrong.append(
                    f"{path.relative_to(REPO_ROOT).as_posix()}:{node.lineno} {node.name}"
                )

    assert wrong == [], (
        "an `Args:` section that names every parameter in signature order "
        "(docs/contributing/writing.qmd)"
    )


def test_a_function_without_a_leading_underscore_documents_what_it_returns() -> None:
    wrong = []
    for path in module_paths():
        for node in interfaces(ast.parse(path.read_text()).body):
            if produces_value(node) and not OUTPUT_SECTION.search(
                ast.get_docstring(node) or ""
            ):
                wrong.append(
                    f"{path.relative_to(REPO_ROOT).as_posix()}:{node.lineno} {node.name}"
                )

    assert wrong == [], (
        "a `Returns:` or `Yields:` section (docs/contributing/writing.qmd)"
    )


def test_a_docstring_summary_fits_one_line_of_88_columns() -> None:
    wide = []
    for path in module_paths():
        lines = path.read_text().split("\n")
        for node in ast.walk(ast.parse("\n".join(lines))):
            if not isinstance(
                node,
                ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
            ):
                continue
            first = node.body[0] if node.body else None
            if not (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                continue
            opener = first.value.lineno - 1
            alone = re.fullmatch(r"\s*[rRuU]?(\"\"\"|''')", lines[opener])
            summary = lines[opener + 1] if alone else lines[opener]
            if len(summary) > 88:
                wide.append(f"{path.relative_to(REPO_ROOT).as_posix()}:{opener + 1}")

    assert wide == [], (
        "a docstring summary is one line of at most 88 columns, indentation included: "
        "shorten it and put the detail in the body (docs/contributing/writing.qmd)"
    )
