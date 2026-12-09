# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Static scans behind ``test_suite_policy.py``.

Each scanner returns the set of offenders for one rule in ``tests/README.md`` as
stable string keys (``path`` or ``path::name``); the policy tests assert that the set is
empty. Pure functions over the repository tree; nothing here imports neurde.
"""

from __future__ import annotations

import ast
import re
import tomllib
from collections.abc import Iterator
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TESTS = REPO_ROOT / "tests"
NEURDE = REPO_ROOT / "neurde"

# Directories under tests/ that do not mirror a neurde/ package.
CROSS_CUTTING = {
    "support",
    "contracts",
    "simulations",
    "experiments",
    "apps",
    "mesh_editor",
    "distributed",
    "campaigns",
}

ASSERTING_CALLS = {
    "raises",
    "warns",
    "approx",
    "fail",
    "assert_close",
    "assert_allclose",
    "assert_equal",
    "assert_array_equal",
    "assert_array_almost_equal",
    "assert_almost_equal",
    "deprecated_call",
}
"""Call names that count as a visible assertion (rule 5)."""

FAKE_TOKENS = re.compile(r"\b(MagicMock|Mock\(|create_autospec|SimpleNamespace)\b")
DUPLICATE_BUILDER = re.compile(
    r"^_(build|make|mk)_|^_(solver|fields|lattice|context|physics|run|discretization|recorder)$"
)
DICT_ROUNDTRIP = re.compile(r"\.(as_mapping|model_dump|to_dict|as_dict)\(")
DICT_ROUNDTRIP_EXEMPT = (
    "tests/config/",
    "tests/io/",
    "tests/campaigns/",
    "tests/apps/",
)
PLATFORM_BRANCH = re.compile(
    r"cuda\.is_available\(\)|platform\.system\(\)|sys\.platform|platform\.machine\(\)"
)
SKIP_CALLEES = {"pytest.skip", "pytest.mark.skip", "pytest.mark.skipif"}
FOR_TESTING = re.compile(r"^\s*(def|class)\s+(\w*_for_test(ing|s)\w*)", re.M)
HYPOTHESIS_STRATEGY_IMPORT = re.compile(
    r"^\s*(from hypothesis(\.extra)?(\.\w+)* import .*\bstrategies\b"
    r"|from hypothesis\.strategies import"
    r"|import hypothesis\.strategies"
    r"|from hypothesis_torch|import hypothesis_torch)",
    re.M,
)
STRATEGIES_MODULE = "tests/support/strategies.py"
EXTERNALS_MODULE = "tests/support/externals.py"
SCANNER_MODULE = "tests/contracts/suite_scan.py"
HAND_WRITTEN_FAKE = re.compile(r"^_?(Fake|Stub|Capture)")

# Distribution name -> top-level import name, where they differ.
IMPORT_NAME_OF = {
    "pyside6": "PySide6",
    "nvidia-ml-py": "pynvml",
    "mpi4py-fft": "mpi4py_fft",
    "griffe": "griffe",
}


def rel(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def test_files() -> Iterator[Path]:
    for path in sorted(TESTS.rglob("test_*.py")):
        if "__pycache__" not in path.parts:
            yield path


def test_tree_files() -> Iterator[Path]:
    """Every Python file under tests/ (helpers included)."""
    for path in sorted(TESTS.rglob("*.py")):
        if "__pycache__" not in path.parts:
            yield path


def neurde_files() -> Iterator[Path]:
    for path in sorted(NEURDE.rglob("*.py")):
        if "__pycache__" not in path.parts:
            yield path


def _tests_in(tree: ast.Module) -> Iterator[ast.FunctionDef | ast.AsyncFunctionDef]:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name.startswith("test_")
        ):
            yield node


def _asserts_visibly(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Assert):
            return True
        if isinstance(node, ast.Call):
            callee = node.func
            name = (
                callee.attr
                if isinstance(callee, ast.Attribute)
                else getattr(callee, "id", "")
            )
            if name in ASSERTING_CALLS:
                return True
    return False


# --------------------------------------------------------------------------- #
# Rule scanners
# --------------------------------------------------------------------------- #


def _neurde_names(tree: ast.Module) -> set[str]:
    """Local names bound to a ``neurde`` module or to something imported from one."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == (
            "neurde"
        ):
            names.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "neurde":
                    names.add(alias.asname or alias.name.split(".")[0])
    return names


def _root_name(node: ast.AST) -> str | None:
    while isinstance(node, (ast.Attribute, ast.Call, ast.Subscript)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


def _dotted(node: ast.AST) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


_PATCH_CALLEES = {
    "patch",
    "mock.patch",
    "unittest.mock.patch",
    "patch.object",
    "mock.patch.object",
    "unittest.mock.patch.object",
    "patch.dict",
    "mock.patch.dict",
    "unittest.mock.patch.dict",
}
_MONKEYPATCH_METHODS = {"setattr", "delattr", "setitem", "delitem"}


def _patched_neurde_target(node: ast.Call, neurde_names: set[str]) -> bool:
    callee = _dotted(node.func)
    if callee in _PATCH_CALLEES:
        method = "patch"
    elif (
        isinstance(node.func, ast.Attribute)
        and node.func.attr in _MONKEYPATCH_METHODS
        and _root_name(node.func.value) == "monkeypatch"
    ):
        method = "monkeypatch"
    else:
        return False
    if not node.args:
        return False
    target = node.args[0]
    if isinstance(target, ast.Constant) and isinstance(target.value, str):
        return target.value.split(".")[0] == "neurde"
    if method == "patch" and not callee.endswith((".object", ".dict")):
        return False
    return _root_name(target) in neurde_names


def fakes_for_neurde_types() -> set[str]:
    """
    Rule 1: stand-ins for neurde-owned types, outside ``tests/support/externals.py``.

    Mock / MagicMock / SimpleNamespace tokens (per file), ``patch`` / ``monkeypatch``
    of a ``neurde.*`` target (per file::line) and hand-written ``Fake*`` / ``Stub*`` /
    ``Capture*`` classes (per file::class). The scanner module itself names the tokens
    it searches for, so it alone is skipped.
    """
    out: set[str] = set()
    for path in test_tree_files():
        key = rel(path)
        if key not in (EXTERNALS_MODULE, SCANNER_MODULE):
            out |= fakes_in_source(key, path.read_text())
    return out


def fakes_in_source(key: str, text: str) -> set[str]:
    """The rule-1 offenders of one module's *text*, named under *key*."""
    out: set[str] = set()
    if FAKE_TOKENS.search(text):
        out.add(key)
    tree = ast.parse(text)
    neurde_names = _neurde_names(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _patched_neurde_target(node, neurde_names):
            out.add(f"{key}::patches neurde (line {node.lineno})")
        elif isinstance(node, ast.ClassDef) and HAND_WRITTEN_FAKE.match(node.name):
            out.add(f"{key}::{node.name}")
    return out


def duplicate_builders() -> set[str]:
    """Rule 2: module-level ``_build_*`` / ``_solver`` style helpers in test modules."""
    out: set[str] = set()
    for path in test_files():
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and DUPLICATE_BUILDER.search(
                node.name
            ):
                out.add(f"{rel(path)}::{node.name}")
    return out


def private_imports() -> set[str]:
    """Rule 3: ``from neurde.x import _private``."""
    out: set[str] = set()
    for path in test_tree_files():
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            if not node.module.startswith("neurde"):
                continue
            for alias in node.names:
                if alias.name.startswith("_"):
                    out.add(f"{rel(path)}::{node.module}.{alias.name}")
    return out


_EXTERNAL_ROOTS = {
    "torch",
    "np",
    "numpy",
    "pytest",
    "sys",
    "os",
    "hypothesis",
    "h5py",
    "self",
    "cls",
}


def private_attribute_reads() -> set[str]:
    """Rule 3: private reads in test modules (one key per offending file)."""
    return {
        rel(path) for path in test_files() if reads_private_attribute(path.read_text())
    }


def reads_private_attribute(text: str) -> bool:
    """Whether *text* reads ``obj._private`` or ``getattr(obj, "_private")`` on a
    receiver that is not an external library."""
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Attribute):
            attr, receiver = node.attr, node.value
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            attr, receiver = node.args[1].value, node.args[0]
        else:
            continue
        if not attr.startswith("_") or attr.startswith("__"):
            continue
        if _root_name(receiver) in _EXTERNAL_ROOTS:
            continue
        return True
    return False


def for_testing_symbols_in_neurde() -> set[str]:
    """Rule 4: production symbols that exist for tests."""
    out: set[str] = set()
    for path in neurde_files():
        for match in FOR_TESTING.finditer(path.read_text()):
            out.add(f"{rel(path)}::{match.group(2)}")
    return out


def dict_roundtrips_in_tests() -> set[str]:
    """Rule 4: tests that unwrap a typed object to a dict to read a field."""
    out: set[str] = set()
    for path in test_files():
        key = rel(path)
        if key.startswith(DICT_ROUNDTRIP_EXEMPT):
            continue
        if DICT_ROUNDTRIP.search(path.read_text()):
            out.add(key)
    return out


def tests_without_visible_assertion() -> set[str]:
    """Rule 5."""
    out: set[str] = set()
    for path in test_files():
        tree = ast.parse(path.read_text())
        for fn in _tests_in(tree):
            if not _asserts_visibly(fn):
                out.add(f"{rel(path)}::{fn.name}")
    return out


def platform_branches() -> set[str]:
    """Rule 7: device / platform branches inside test modules."""
    out: set[str] = set()
    for path in test_files():
        if PLATFORM_BRANCH.search(path.read_text()):
            out.add(rel(path))
    return out


def declared_optional_imports() -> set[str]:
    """Top-level import names of every optional extra and every dependency group."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    names: set[str] = set()
    optional = [
        *pyproject["project"]["optional-dependencies"].values(),
        *pyproject.get("dependency-groups", {}).values(),
    ]
    for group in optional:
        for requirement in group:
            if not isinstance(requirement, str):
                continue
            dist = re.split(r"[\[<>=!~ ;]", requirement, maxsplit=1)[0].strip().lower()
            names.add(IMPORT_NAME_OF.get(dist, dist.replace("-", "_")))
    return names


def importorskip_of_core_dependencies() -> set[str]:
    """Rule 8: ``importorskip`` on something that is not an optional extra."""
    allowed = {name.lower() for name in declared_optional_imports()}
    out: set[str] = set()
    pattern = re.compile(r"importorskip\(\s*[\"']([\w.]+)[\"']")
    for path in test_tree_files():
        for match in pattern.finditer(path.read_text()):
            module = match.group(1).split(".")[0]
            if module.lower() not in allowed:
                out.add(f"{rel(path)}::{match.group(1)}")
    return out


def _cites_issue(node: ast.Call) -> bool:
    strings = [
        sub.value
        for arg in (*node.args, *(kw.value for kw in node.keywords))
        for sub in ast.walk(arg)
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
    ]
    return any("docs/notes/" in text for text in strings)


def skips_without_issue() -> set[str]:
    """
    Rule 9: ``pytest.mark.skip`` / ``skipif`` / ``pytest.skip`` whose reason does not
    name a ``docs/notes/`` page (``pytest.skip`` counts anywhere in a test module).
    """
    out: set[str] = set()
    for path in test_files():
        out |= skips_in_source(rel(path), path.read_text())
    return out


def skips_in_source(key: str, text: str) -> set[str]:
    """The rule-9 offenders of one module's *text*, named under *key*."""
    return {
        f"{key}::{_dotted(node.func)} (line {node.lineno})"
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.Call)
        and _dotted(node.func) in SKIP_CALLEES
        and not _cites_issue(node)
    }


def hypothesis_strategies_outside_support() -> set[str]:
    """Rule 11: strategies come from ``tests/support/strategies.py`` only."""
    out: set[str] = set()
    for path in test_tree_files():
        key = rel(path)
        if key == STRATEGIES_MODULE:
            continue
        if HYPOTHESIS_STRATEGY_IMPORT.search(path.read_text()):
            out.add(key)
    return out


def test_dirs_without_neurde_mirror() -> set[str]:
    """Layout: every test directory mirrors a neurde package."""
    out: set[str] = set()
    for path in sorted(TESTS.rglob("*")):
        if not path.is_dir() or "__pycache__" in path.parts:
            continue
        parts = path.relative_to(TESTS).parts
        if parts[0] in CROSS_CUTTING or parts[0] == "__pycache__":
            continue
        if not (NEURDE / Path(*parts)).is_dir():
            out.add(rel(path) + "/")
    return out


def loose_modules_at_tests_root() -> set[str]:
    """Layout: nothing directly under ``tests/`` but ``conftest.py`` and the README."""
    keep = {"conftest.py", "README.md", "__init__.py"}
    return {rel(p) for p in TESTS.iterdir() if p.is_file() and p.name not in keep}


def empty_test_dirs() -> set[str]:
    """Layout: every test directory holds a file (``__pycache__`` does not count)."""
    out: set[str] = set()
    for path in sorted(TESTS.rglob("*")):
        if not path.is_dir() or "__pycache__" in path.parts:
            continue
        has_file = any(
            p.is_file() and "__pycache__" not in p.parts for p in path.rglob("*")
        )
        if not has_file:
            out.add(rel(path) + "/")
    return out
