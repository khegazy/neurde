# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold ``SOLVER_REGISTRY`` and the ``@register_solver`` decorator that fills it.

The registry maps a solver type name to its class. The decorator rejects a second class
under one name. The registry fills at the first call of
:func:`~neurde.solver.get_solver_class`, which imports ``plugins.py``, and not when this
module is imported. The solvers import the equilibria, which import the solver base, so
``neurde.solver`` cannot import the solvers as it is imported without a cycle. A reader
that needs the registry full calls ``get_solver_class`` first, or
``ensure_package_plugins("neurde.solver")``. This file is separate from
``neurde/solver/__init__.py`` because the solver families import it and sit below the
package.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neurde.solver.base.solver import BaseSolver

SOLVER_REGISTRY: dict[str, type[BaseSolver]] = {}
"""
The solver classes, by the type name that a case's ``solver.type`` uses.

The registry holds the built-in families once :func:`~neurde.solver.get_solver_class` has
run, or ``ensure_package_plugins("neurde.solver")``, and not before.
"""


def register_solver[TSolver: BaseSolver](
    name: str,
) -> Callable[[type[TSolver]], type[TSolver]]:
    """
    Register a solver class under a name with a class decorator.

    Registering the same class again under the same name does nothing, so a module can
    be imported twice. A different class under a registered name raises ``ValueError``
    when the decorator runs. The decorator also sets ``name`` on the class. The
    decorator keeps the type of the class for type checkers. A bare
    ``Callable[[type], type]`` would erase it.

    Args:
        name: The registry key. A case's ``solver.type`` names it.

    Returns:
        The class decorator. It returns the class it registers.
    """

    def decorator(cls: type[TSolver]) -> type[TSolver]:
        existing = SOLVER_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Solver name '{name}' is already registered to "
                f"{existing.__module__}.{existing.__qualname__}; cannot "
                f"re-register it for {cls.__module__}.{cls.__qualname__}."
            )
        SOLVER_REGISTRY[name] = cls
        cls.name = name
        return cls

    return decorator


__all__ = ["SOLVER_REGISTRY", "register_solver"]
