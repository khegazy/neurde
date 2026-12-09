# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Repository-layout guards: files that must (or must not) exist in the tree."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import neurde
import pytest


def test_get_model_s_signature_is_declared_once() -> None:
    """`neurde/__init__.py` declares `get_model`'s overloads; a stub beside it would be a
    second declaration that type checkers read instead, and one that falls behind."""
    assert not (Path(neurde.__file__).parent / "__init__.pyi").exists()


@pytest.mark.parametrize(
    "module",
    [
        "neurde.simulation.rollout_state",
        "neurde.solver",
        "neurde.io",
        "neurde.simulation",
        "neurde.runtime",
        "neurde.training",
        "neurde.evaluation",
        "neurde.viz",
    ],
)
def test_every_package_imports_first_in_a_fresh_interpreter(module: str) -> None:
    """An import cycle only bites for some entry points; each package must load cold."""
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_every_directory_of_neurde_with_modules_is_a_package() -> None:
    """Setuptools ships only directories with an ``__init__.py``; one without is left
    out of the wheel while an editable install still imports it as a namespace package,
    so the installed ``neurde`` fails with a ``ModuleNotFoundError`` nothing here would
    show."""
    neurde_dir = Path(neurde.__file__).parent
    bare = [
        str(d.relative_to(neurde_dir.parent))
        for d in sorted(neurde_dir.rglob("*"))
        if d.is_dir()
        and "__pycache__" not in d.parts
        and any(d.glob("*.py"))
        and not (d / "__init__.py").exists()
    ]

    assert bare == []


GRID_VIEW_ATTRIBUTES = ("local_grid", "layout")
"""Attributes that are one rank's view of the grid under decomposition."""


def test_physics_scales_are_derived_from_the_global_grid_not_a_ranks_view() -> None:
    """
    Rule: `update_spatial_variables` never reads ``local_grid`` or ``layout``.

    Reynolds, viscosity, resistivity and the convective time describe the whole flow;
    derived from a rank's brick they would give every rank a different relaxation time,
    and a decomposed run would not solve the configured physics. Physics read
    the global ``grid`` they are handed for them.
    """
    physics_dir = Path(neurde.__file__).parent / "physics_schemes"
    offenders: list[str] = []
    for path in sorted(physics_dir.rglob("*.py")):
        if path.name.startswith("_"):
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            for item in node.body:
                if not (
                    isinstance(item, ast.FunctionDef)
                    and item.name == "update_spatial_variables"
                ):
                    continue
                offenders.extend(
                    f"{path.name}:{sub.lineno}"
                    for sub in ast.walk(item)
                    if isinstance(sub, ast.Attribute)
                    and sub.attr in GRID_VIEW_ATTRIBUTES
                )
    assert not offenders, (
        "update_spatial_variables reads this rank's view of the grid "
        f"(use the global grid for flow-wide scales): {offenders}"
    )


REPO_ROOT = Path(__file__).resolve().parents[2]
SLURM_SCRIPTS = ["submit_frontier.sh", "submit_perlmutter.sh"]


@pytest.mark.parametrize("script", SLURM_SCRIPTS)
def test_a_machine_script_exists_and_starts_with_a_bash_shebang(script: str) -> None:
    """Slurm runs the file as-is: without the shebang it would be read by `sh`."""
    path = REPO_ROOT / "slurm_scripts" / script

    assert path.exists()
    assert path.read_text().startswith("#!/bin/bash")


@pytest.mark.parametrize("script", SLURM_SCRIPTS)
def test_a_machine_script_has_valid_bash_syntax(script: str) -> None:
    """A syntax error in a submitter is found when the job is queued, hours later."""
    result = subprocess.run(
        ["bash", "-n", str(REPO_ROOT / "slurm_scripts" / script)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, f"Bash syntax error: {result.stderr}"


def test_slurm_scripts_are_machine_entrypoints_only() -> None:
    """One submitter per machine; a case- or run-specific script belongs in a
    campaign."""
    scripts = {path.name for path in (REPO_ROOT / "slurm_scripts").glob("*.sh")}

    assert scripts == set(SLURM_SCRIPTS)


# ----------------- the Fields carrier contract (docs/kinetic-theory/fields.qmd) ---- #

FIELDS_DEV_ALLOWLIST = frozenset(
    {
        "neurde/fields/carrier.py",
        "neurde/fields/constants.py",
        "neurde/fields/dev.py",
        "neurde/fields/__init__.py",
        "neurde/data/sample.py",
    }
)
"""Implementation of the dev partition — not physics usage."""

FIELDS_DEV_USAGE = (re.compile(r"\bfields\.dev\b"), re.compile(r"\.dev\["))


def test_production_code_omits_fields_dev() -> None:
    """Merged neurde code must not reference fields.dev: physics scratch is pre-merge
    only (see docs/kinetic-theory/fields.qmd, dev partition)."""
    violations = [
        rel
        for path in sorted((REPO_ROOT / "neurde").rglob("*.py"))
        if (rel := path.relative_to(REPO_ROOT).as_posix()) not in FIELDS_DEV_ALLOWLIST
        and any(pattern.search(path.read_text()) for pattern in FIELDS_DEV_USAGE)
    ]

    assert not violations, (
        "Remove fields.dev usage before merge (promote to variables() or "
        "solver state):\n" + "\n".join(f"  - {v}" for v in violations)
    )


AS_MAPPING_ALLOWLIST = frozenset(
    {
        "neurde/physics_schemes/base/physics_parameters.py",
        "neurde/runtime/control/resume.py",
        "neurde/physics_schemes/base/freestream.py",
        "neurde/solver/base/convection_reference.py",
        "neurde/solver/lbm/boundaries/walls/manager.py",
        "neurde/viz/figures/evaluation.py",
        "neurde/data/synthetic/system_parameters.py",
    }
)
"""
Readers that resolve a parameter by name (a selector, a resume key list, a viz panel
generic over physics, ...).

Everything else reads a typed field: this list only
shrinks.
"""

AS_MAPPING_CALL = re.compile(r"\.as_mapping\(")


def test_physics_parameters_are_read_by_field_not_by_key() -> None:
    """
    The `as_mapping` projection is for name resolution.

    A reader that knows which
    parameter it needs reads the field, off the physics' own class
    (`NeurdeContext.physics_parameters_as`), so a misspelt or absent name is an error
    at the call site and not a silent default.
    """
    violations = [
        rel
        for path in sorted((REPO_ROOT / "neurde").rglob("*.py"))
        if (rel := path.relative_to(REPO_ROOT).as_posix()) not in AS_MAPPING_ALLOWLIST
        and AS_MAPPING_CALL.search(path.read_text())
    ]

    assert not violations, (
        "Read the typed field (ctx.physics_parameters_as(...)) instead of "
        "as_mapping:\n" + "\n".join(f"  - {v}" for v in violations)
    )


_NUMERIC_CONSTRUCTORS = frozenset(
    {"tensor", "as_tensor", "zeros", "ones", "full", "arange"}
)
FINFO_GUARD = re.compile(r"torch\.finfo\([^)]*\)\.(eps|tiny)")
FINFO_ALLOWLIST = frozenset({"neurde/context/numeric.py", "neurde/utils/tensor.py"})
"""
Where a precision's roundoff / smallest-normal guard is read off `torch.finfo`:

`Numeric.eps` / `Numeric.floor` and `dtype_eps` / `dtype_tiny` wrap it.
"""


def _restates_numeric(call: ast.Call) -> bool:
    """A `torch.<constructor>` call that spells out the run's dtype and device."""
    function = call.func
    if not (
        isinstance(function, ast.Attribute)
        and isinstance(function.value, ast.Name)
        and function.value.id == "torch"
        and function.attr in _NUMERIC_CONSTRUCTORS
    ):
        return False
    keywords = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
    return all(
        keywords.get(name, "").endswith(f"numeric.{name}")
        for name in ("dtype", "device")
    )


def _clamps_to_a_numeric_guard(call: ast.Call) -> bool:
    """`x.clamp_min(numeric.eps)`, `x.clamp(min=numeric.floor)`, `torch.clamp(x,
    min=...)`."""
    if not (
        isinstance(call.func, ast.Attribute)
        and call.func.attr in {"clamp", "clamp_min"}
    ):
        return False
    bounds = [ast.unparse(a) for a in call.args] + [
        ast.unparse(kw.value) for kw in call.keywords if kw.arg == "min"
    ]
    return any(b.endswith(("numeric.eps", "numeric.floor")) for b in bounds)


def test_a_tensor_in_the_runs_precision_comes_from_numeric() -> None:
    """
    Where a `Numeric` is at hand, `numeric.tensor / zeros / ones / full / arange` make a
    tensor of its dtype and device, and the guards are `numeric.eps` / `numeric.floor`.

    Spelling out `dtype=numeric.dtype, device=numeric.device` is the
    same thing with a way to get one of them wrong; `torch.finfo(...).eps` is the same
    number read around the run.
    """
    restated = [
        f"{rel}:{call.lineno}"
        for path in sorted((REPO_ROOT / "neurde").rglob("*.py"))
        for rel in [path.relative_to(REPO_ROOT).as_posix()]
        for call in ast.walk(ast.parse(path.read_text()))
        if isinstance(call, ast.Call) and _restates_numeric(call)
    ]
    clamps = [
        f"{rel}:{call.lineno}"
        for path in sorted((REPO_ROOT / "neurde").rglob("*.py"))
        for rel in [path.relative_to(REPO_ROOT).as_posix()]
        for call in ast.walk(ast.parse(path.read_text()))
        if isinstance(call, ast.Call) and _clamps_to_a_numeric_guard(call)
    ]
    finfo_guards = [
        rel
        for path in sorted((REPO_ROOT / "neurde").rglob("*.py"))
        if (rel := path.relative_to(REPO_ROOT).as_posix()) not in FINFO_ALLOWLIST
        and FINFO_GUARD.search(path.read_text())
    ]

    assert not restated, "Use numeric.tensor/zeros/ones/full/arange:\n" + "\n".join(
        f"  - {site}" for site in restated
    )
    assert not clamps, "Use numeric.clamp_eps / clamp_floor:\n" + "\n".join(
        f"  - {site}" for site in clamps
    )
    assert not finfo_guards, "Use numeric.eps / dtype_eps / dtype_tiny:\n" + "\n".join(
        f"  - {site}" for site in finfo_guards
    )


def test_group_initializers_use_make_fields() -> None:
    """Group ICs build catalog-backed live carriers through the solver (`make_fields`,
    or `paint_observables`, which does), never `Fields.build` directly."""
    init_files = sorted((REPO_ROOT / "simulations").rglob("initialize*.py"))
    assert init_files, "expected group initialize modules"
    for path in init_files:
        text = path.read_text()
        if "def init_" not in text and "def initialize" not in text:
            continue
        name = path.relative_to(REPO_ROOT)
        assert "make_fields" in text or "paint_observables" in text, (
            f"{name} must return solver.make_fields(...) or paint_observables(...)"
        )
        assert "Fields.build" not in text, (
            f"{name} must not construct Fields.build directly"
        )


def test_neurde_production_avoids_raw_catalog_none_build() -> None:
    """Production code uses Fields.ephemeral(); `catalog=None` on `Fields.build` is
    reserved for `Fields.ephemeral` internals."""
    pattern = re.compile(r"Fields\.build\([^)]*catalog\s*=\s*None", re.DOTALL)
    violations = [
        str(path.relative_to(REPO_ROOT))
        for path in sorted((REPO_ROOT / "neurde").rglob("*.py"))
        if pattern.search(path.read_text())
    ]

    assert not violations, (
        "Use Fields.ephemeral() instead of Fields.build(catalog=None) in:\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


def _body_without_docstring(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[ast.stmt]:
    body = fn.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


def _only_forwards_its_parameters(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """
    One call (returned or bare) whose every argument is one of ``fn``'s own parameters,
    each passed exactly once and nothing else.

    A function with no parameters forwards nothing; it is a named read, which is a
    different thing.
    """
    body = _body_without_docstring(fn)
    if len(body) != 1 or not isinstance(body[0], ast.Return | ast.Expr):
        return False
    call = body[0].value
    if not isinstance(call, ast.Call):
        return False
    arguments = fn.args
    params = [
        a.arg
        for a in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
        if a.arg not in {"self", "cls"}
    ]
    passed = [a.value if isinstance(a, ast.Starred) else a for a in call.args]
    passed += [keyword.value for keyword in call.keywords]
    if not params or not all(isinstance(value, ast.Name) for value in passed):
        return False
    return sorted(
        value.id for value in passed if isinstance(value, ast.Name)
    ) == sorted(params)


def private_forwarders() -> set[str]:
    """
    Private functions and methods that only rename one call.

    Exempt: anything decorated (overrides, properties, fixtures, compile boundaries are
    structural) and nested functions (callbacks and closures capture state).
    """
    root = Path(neurde.__file__).resolve().parents[1]
    found: set[str] = set()
    for tree_root in ("neurde", "tests"):
        for path in sorted((root / tree_root).rglob("*.py")):
            tree = ast.parse(path.read_text(), filename=str(path))
            scopes: list[ast.Module | ast.ClassDef] = [tree]
            scopes += [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
            for scope in scopes:
                for fn in scope.body:
                    if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
                        continue
                    private = fn.name.startswith("_") and not fn.name.startswith("__")
                    if (
                        private
                        and not fn.decorator_list
                        and _only_forwards_its_parameters(fn)
                    ):
                        found.add(f"{path.relative_to(root).as_posix()}::{fn.name}")
    return found


def test_a_private_function_does_more_than_rename_one_call() -> None:
    """
    Rule: no private function whose body is one call that passes its own parameters
    straight through.

    Such a function adds a name, a definition and a jump to read, and gives nothing
    back: call the thing it wraps. A private helper earns its place by naming a concept,
    binding a constant, deferring an import, being called from several places, or being
    a hook; none of those is a pure forwarder.
    """
    offenders = private_forwarders()

    assert not offenders, "inline these:\n  " + "\n  ".join(sorted(offenders))


def test_the_forwarder_rule_tells_a_forwarder_from_a_helper() -> None:
    def parsed(source: str) -> ast.FunctionDef:
        function = ast.parse(source).body[0]
        assert isinstance(function, ast.FunctionDef)
        return function

    assert _only_forwards_its_parameters(parsed("def _f(a, b):\n    return g(a, b)\n"))
    assert _only_forwards_its_parameters(parsed("def _f(self, a):\n    self.w.go(a)\n"))
    assert _only_forwards_its_parameters(
        parsed("def _f(a, b):\n    return g(y=b, x=a)\n")
    )
    assert not _only_forwards_its_parameters(parsed("def _f(a):\n    return g(a, 1)\n"))
    assert not _only_forwards_its_parameters(parsed("def _f(a):\n    return g(a, K)\n"))
    assert not _only_forwards_its_parameters(parsed("def _f(a, b):\n    return g(a)\n"))
    assert not _only_forwards_its_parameters(
        parsed("def _f(self):\n    return self.x.get()\n")
    )
    assert not _only_forwards_its_parameters(parsed("def _f(a):\n    return a + 1\n"))
    assert not _only_forwards_its_parameters(
        parsed("def _f(a):\n    x = g(a)\n    return x\n")
    )


def private_imports_between_modules() -> set[str]:
    """``from <neurde module> import _name`` in ``neurde/``: one module reaching for
    another's private name (absolute or relative import)."""
    root = Path(neurde.__file__).resolve().parent
    found: set[str] = set()
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            from_neurde = (
                node.level > 0 or (node.module or "").split(".")[0] == "neurde"
            )
            for alias in node.names:
                private = alias.name.startswith("_") and not alias.name.startswith("__")
                if from_neurde and private:
                    found.add(
                        f"{path.relative_to(root.parent).as_posix()}:{node.lineno} "
                        f"{'.' * node.level}{node.module or ''} import {alias.name}"
                    )
    return found


def test_a_module_does_not_import_a_private_name_from_another() -> None:
    """
    Rule: a name another module needs is public.

    A leading underscore says "internal to this module"; importing one across a module
    boundary makes it a public API with the wrong spelling, and hides it from the
    reader who goes looking for what the module offers. Rename it, and give it a
    docstring if it earns one.
    """
    offenders = private_imports_between_modules()

    assert not offenders, "make these public:\n  " + "\n  ".join(sorted(offenders))


def private_members_used_across_files() -> set[str]:
    """
    ``obj._name`` in ``neurde/``, where ``obj`` is not ``self``/``cls`` and ``_name`` is
    a private method, field or attribute that a neurde class in *another file* defines.

    An object reaching into another's internals is either a collaborator (give it a
    public name) or the wrong owner for the logic (move the logic). Third-party
    internals (``torch._dynamo``) and names no neurde class defines are not this rule's.
    """
    root = Path(neurde.__file__).resolve().parent
    trees = {
        path: ast.parse(path.read_text(), filename=str(path))
        for path in sorted(root.rglob("*.py"))
    }

    def private(name: str) -> bool:
        return name.startswith("_") and not (
            name.startswith("__") and name.endswith("__")
        )

    defined_in: dict[str, set[Path]] = {}
    members_of: dict[tuple[Path, str], set[str]] = {}
    for path, tree in trees.items():
        for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
            members = members_of.setdefault((path, cls.name), set())
            for item in cls.body:
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
                    members.add(item.name)
                elif isinstance(item, ast.AnnAssign) and isinstance(
                    item.target, ast.Name
                ):
                    members.add(item.target.id)
                elif isinstance(item, ast.Assign):
                    members.update(
                        t.id for t in item.targets if isinstance(t, ast.Name)
                    )
            for node in ast.walk(cls):
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.ctx, ast.Store)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "self"
                ):
                    members.add(node.attr)
            for name in members:
                if private(name):
                    defined_in.setdefault(name, set()).add(path)

    found: set[str] = set()
    for path, tree in trees.items():
        for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
            own = members_of[(path, cls.name)]
            for node in ast.walk(cls):
                if not (isinstance(node, ast.Attribute) and private(node.attr)):
                    continue
                base = node.value
                if isinstance(base, ast.Name) and base.id in {"self", "cls"}:
                    continue
                if isinstance(base, ast.Call) and ast.unparse(base.func) == "super":
                    continue
                elsewhere = defined_in.get(node.attr, set()) - {path}
                if (
                    node.attr not in own
                    and elsewhere
                    and path not in defined_in.get(node.attr, set())
                ):
                    found.add(
                        f"{path.relative_to(root.parent).as_posix()}:{node.lineno} "
                        f"{ast.unparse(base)[:40]}.{node.attr}"
                    )
    return found


def test_an_object_does_not_reach_into_the_private_members_of_another() -> None:
    """
    Rule: what another object needs from this one is public.

    Rename it when the other object is a collaborator (the rollout drivers use the solver's
    recorder), or move the logic onto its owner when the reaching code is really that
    object's job.
    """
    offenders = private_members_used_across_files()

    assert not offenders, "make these public or move the logic:\n  " + "\n  ".join(
        sorted(offenders)
    )


def concrete_physics_imports_from_the_shared_layers() -> set[str]:
    """Imports of one concrete physics package (``neurde.physics_schemes.mhd``, ...) from
    ``neurde/physics_schemes/base`` or ``neurde/physics_schemes/common``, relative imports
    included."""
    physics = Path(neurde.__file__).resolve().parent / "physics_schemes"
    shared = {"base", "common"}
    concrete = {
        path.name
        for path in physics.iterdir()
        if (path / "__init__.py").exists() and path.name not in shared
    }
    found: set[str] = set()
    for layer in sorted(shared):
        for path in sorted((physics / layer).rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    prefix = {0: "", 2: "neurde.physics_schemes."}.get(node.level)
                    modules = [] if prefix is None else [prefix + node.module]
                else:
                    continue
                for module in modules:
                    parts = module.split(".")
                    if (
                        parts[:2] == ["neurde", "physics_schemes"]
                        and parts[2:3]
                        and (parts[2] in concrete)
                    ):
                        found.add(
                            f"{path.relative_to(physics.parent).as_posix()}:"
                            f"{node.lineno} {module}"
                        )
    return found


def test_the_shared_physics_layers_do_not_import_a_concrete_physics() -> None:
    """
    Rule: a concrete physics builds on ``base`` and ``common``, never the reverse.

    What differs by physics is asked of the physics (a classmethod on ``BasePhysics`` it
    overrides), or lives in its own package; a shared module that names one physics has
    made every physics depend on it.
    """
    offenders = concrete_physics_imports_from_the_shared_layers()

    assert not offenders, (
        "move these onto the physics that owns them:\n  "
        + "\n  ".join(sorted(offenders))
    )
