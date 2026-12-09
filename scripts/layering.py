# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The layers of ``neurde/`` and the scan for imports that point up them.

An import can go to the module's own layer or a lower one. The rule holds for an import
at the top of a module and for one inside a function. It does not hold under
``TYPE_CHECKING``, which the scan skips. The layers, lowest first, are the order in
which to read the code. A package of the table never needs a package above it to say
what it is. The solver families of ``PEERS`` must not import one another either.

``tests/contracts/test_layering.py`` fails on an upward import. Run the module to list
them::

    python scripts/layering.py

The command exits with 1 when it finds one. Fix it by moving the code down to the layer
that needs it, or by moving the module up in the table when it assembles what lies
below.

The top layer is ``neurde.api``, the modules that name the public API by concept. Each
one imports from every layer below, and nothing in ``neurde`` imports it.

A package that is not in the table is not checked, as an importer or as an importee.

The module is a script because it reads the source text of ``neurde/`` and never imports
it. ``tests/contracts/test_layering.py`` imports its scan.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LAYERS: tuple[tuple[str, ...], ...] = (
    (
        "neurde.constants",
        "neurde.utils",
        "neurde.config",
        "neurde.units",
        "neurde.physics_schemes.base.pressure",
        "neurde.lattice.velocity_set",
        "neurde.ibm.delta",
    ),
    (
        "neurde.grid",
        "neurde.fields",
        "neurde.logging",
        "neurde.runtime.distributed",
        "neurde.forcing.variables",
        "neurde.obstacles.identity",
        "neurde.simulation.statistics",
        "neurde.simulation.metrics",
        "neurde.simulation.component_log",
        "neurde.simulation.protocols",
        "neurde.simulation.walltime",
        "neurde.simulation.exceptions",
        "neurde.data.protocols",
    ),
    (
        "neurde.context",
        "neurde.initialization.hooks",
        "neurde.initialization.context",
        "neurde.normalization",
        "neurde.checkpoints",
        "neurde.io",
        "neurde.units.optimal",
        "neurde.physics_schemes.common.capabilities",
    ),
    (
        "neurde.obstacles",
        "neurde.calculators",
        "neurde.lattice",
        "neurde.kinetic",
        "neurde.subgrid",
    ),
    ("neurde.physics_schemes",),
    (
        "neurde.context.build",
        "neurde.forcing",
        "neurde.porous",
        "neurde.equilibrium_closures",
        "neurde.ibm",
        "neurde.solver.base",
        "neurde.solver.registry",
        "neurde.simulation",
        "neurde.runtime.control",
    ),
    ("neurde.solver.lbm", "neurde.solver.finite_volume", "neurde.solver.surrogate"),
    (
        "neurde.solver",
        "neurde.simulation.access",
    ),
    ("neurde.runtime", "neurde.data", "neurde.initialization"),
    (
        "neurde.training",
        "neurde.evaluation",
        "neurde.simulation.run_from_config",
        "neurde.simulation.rollout_start",
        "neurde.simulation.files",
        "neurde.diagnostics",
        "neurde.viz",
    ),
    ("neurde.apps", "neurde.campaigns"),
    ("neurde.api",),
)
"""
Lowest first.

A longer prefix wins (``neurde.lattice.velocity_set`` is below
``neurde.lattice``).
"""

PEERS: tuple[str, ...] = (
    "neurde.solver.lbm",
    "neurde.solver.finite_volume",
    "neurde.solver.surrogate",
)
"""Packages of one layer that do not import one another: the solver families."""

COMPOSITION_ROOTS: frozenset[str] = frozenset({"neurde/solver/plugins.py"})
"""Modules that register every family by importing it; they import across layers."""


def _in(module: str, prefix: str) -> bool:
    """Tell whether a module is the prefix or lies under it."""
    return module == prefix or module.startswith(prefix + ".")


def layer_of(module: str) -> int | None:
    """
    Find the layer that a module belongs to.

    The longest matching prefix of ``LAYERS`` wins.

    Args:
        module: The dotted module name.

    Returns:
        The index of the layer, 0 for the lowest. None when the table has no prefix of
        it.
    """
    best: tuple[int, int] | None = None
    for index, layer in enumerate(LAYERS):
        for prefix in layer:
            if _in(module, prefix) and (best is None or len(prefix) > best[1]):
                best = (index, len(prefix))
    return None if best is None else best[0]


def peer_of(module: str) -> str | None:
    """
    Find the solver family that a module belongs to.

    Args:
        module: The dotted module name.

    Returns:
        The entry of ``PEERS`` that is a prefix of the module, or None.
    """
    return next((peer for peer in PEERS if _in(module, peer)), None)


def module_name(path: Path) -> str:
    """
    Name the module that a source file defines.

    Args:
        path: A source file under the repository root.

    Returns:
        The dotted name. A package's ``__init__.py`` gives the name of the package.
    """
    parts = list(path.relative_to(ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _under_type_checking(tree: ast.AST) -> set[int]:
    """Collect the ids of the nodes under an ``if TYPE_CHECKING`` block."""
    inside: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.dump(node.test):
            inside |= {id(child) for child in ast.walk(node)}
    return inside


def imported_modules(path: Path, known: frozenset[str]) -> Iterator[str]:
    """
    Yield the ``neurde`` modules that a file imports outside ``TYPE_CHECKING``.

    Only an absolute import counts. ``from neurde.a import b`` yields ``neurde.a.b`` when
    that is a module and ``neurde.a`` otherwise.

    Args:
        path: The source file.
        known: The dotted names of every module of ``neurde/``.

    Yields:
        The dotted name of each imported module.
    """
    tree = ast.parse(path.read_text())
    skipped = _under_type_checking(tree)
    for node in ast.walk(tree):
        if id(node) in skipped:
            continue
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names if _in(a.name, "neurde"))
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if not _in(node.module, "neurde"):
                continue
            for alias in node.names:
                submodule = f"{node.module}.{alias.name}"
                yield submodule if submodule in known else node.module


def known_modules() -> frozenset[str]:
    """
    Collect the dotted names of every module of ``neurde/``.

    Returns:
        The names, with a package's ``__init__.py`` named by the package.
    """
    return frozenset(module_name(p) for p in (ROOT / "neurde").rglob("*.py"))


def upward_imports() -> dict[str, list[str]]:
    """
    Scan ``neurde/`` for imports that go against the layers.

    An import goes against the layers when its target lies in a higher layer or in
    another solver family of ``PEERS``. A module that contains the other, or lies in it,
    is skipped. So are the files of ``COMPOSITION_ROOTS`` and the packages that the
    table does not list.

    Returns:
        The importer files, relative to the repository, mapped to the sorted modules
        that each imports against the layers.
    """
    known = known_modules()
    found: dict[str, set[str]] = defaultdict(set)
    for path in sorted((ROOT / "neurde").rglob("*.py")):
        relative = path.relative_to(ROOT).as_posix()
        if relative in COMPOSITION_ROOTS:
            continue
        me = module_name(path)
        mine = layer_of(me)
        if mine is None:
            continue
        for target in imported_modules(path, known):
            theirs = layer_of(target)
            if theirs is None or _in(me, target) or _in(target, me):
                continue
            my_peer, their_peer = peer_of(me), peer_of(target)
            sibling = my_peer is not None and their_peer not in (None, my_peer)
            if theirs > mine or sibling:
                found[relative].add(target)
    return {file: sorted(mods) for file, mods in found.items()}


def upward_imports_through_packages(importer: str) -> dict[str, list[str]]:
    """
    Scan for upward imports that a package makes through the ``__init__`` of another.

    Importing ``a.b.c`` runs the ``__init__.py`` of ``a`` and ``a.b`` first. When one of
    them imports a module of a higher layer, the importer loads that module too. The scan
    of :func:`upward_imports` does not see this edge. This one follows it, through the
    ``__init__`` files of every package that an import passes. The root package ``neurde``
    is skipped.

    Args:
        importer: The dotted name of a package or module. Only the files under it are
            scanned.

    Returns:
        The importer files, relative to the repository, mapped to the sorted modules
        that each loads from a higher layer.
    """
    known = known_modules()
    imports_of_init: dict[str, set[str]] = {}

    def init_imports(package: str) -> set[str]:
        if package not in imports_of_init:
            init = ROOT / Path(*package.split(".")) / "__init__.py"
            imports_of_init[package] = (
                set(imported_modules(init, known)) if init.exists() else set()
            )
        return imports_of_init[package]

    found: dict[str, set[str]] = defaultdict(set)
    for path in sorted((ROOT / "neurde").rglob("*.py")):
        relative = path.relative_to(ROOT).as_posix()
        me = module_name(path)
        mine = layer_of(me)
        if relative in COMPOSITION_ROOTS or mine is None or not _in(me, importer):
            continue
        loaded: set[str] = set()
        pending = list(imported_modules(path, known))
        while pending:
            module = pending.pop()
            if module in loaded:
                continue
            loaded.add(module)
            parts = module.split(".")
            for size in range(2, len(parts)):
                package = ".".join(parts[:size])
                if not _in(me, package):
                    pending.extend(init_imports(package))
        for module in loaded:
            theirs = layer_of(module)
            if theirs is None or _in(me, module) or _in(module, me):
                continue
            if theirs > mine:
                found[relative].add(module)
    return {file: sorted(mods) for file, mods in found.items()}


def main() -> int:
    """
    Print the upward imports of ``neurde/``.

    Returns:
        The exit status: 1 when there is an upward import, 0 otherwise.
    """
    found = upward_imports()
    for file, mods in found.items():
        print(f"upward import: {file} -> {', '.join(mods)}")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
