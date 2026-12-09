# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Eager-step swap and compile-arm predicate of the LBM solver.

``eager_solver_step`` swaps the compiled step kernels of an LBM solver back to their
eager methods. ``iterative_equilibrium_on_solver`` is the predicate that
``LBMSolver.compile_core`` reads to pick the compile arm.

Evaluation and chunked training share the swap, and the solver reads the predicate. The
layout record itself is ``CompileLayout`` in ``solver/base/compile_layout.py``.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from neurde.equilibrium_closures.numeric.maxent import MaxentEquilibrium

if TYPE_CHECKING:
    from neurde.normalization.normalize import Normalize
    from neurde.solver.lbm.solver import LBMSolver


# Compiled step attrs → the eager stash ``LBMSolver.compile_core`` leaves beside them.
_EAGER_STEP_ATTRS = (
    ("step", "_step_eager"),
    ("single_step_collide_advect", "single_step_collide_advect_eager"),
)


@contextmanager
def eager_solver_step(solver: Normalize) -> Generator[None]:
    """
    Restore the eager step kernels of a solver for the duration of a block.

    Mid-train validation and no-grad probe forwards run under ``grad_mode=False``.
    Dynamo guards compiled graphs on that global, so a flip between train and eval
    recompiles the step and retains the inductor and HIP caches. Swapping back to the
    stashed eager methods avoids that. It keeps the compiled artifact of training. The
    block restores the compiled methods on exit.

    Args:
        solver: The solver whose ``step`` and ``single_step_collide_advect`` attributes
            are swapped for their stashed eager methods, when it has a stash.

    Yields:
        None. The solver runs eager inside the block.
    """
    swaps: list[tuple[Any, str, Any]] = []
    for attr, eager_attr in _EAGER_STEP_ATTRS:
        eager = getattr(solver, eager_attr, None)
        if eager is not None and hasattr(solver, attr):
            swaps.append((solver, attr, getattr(solver, attr)))
            setattr(solver, attr, eager)
    try:
        yield
    finally:
        for owner, attr, compiled in swaps:
            setattr(owner, attr, compiled)


def iterative_equilibrium_on_solver(solver: LBMSolver) -> bool:
    """
    Tell whether any equilibrium of a solver iterates with damped Newton steps.

    The Levermore (maximum-entropy) family does.

    Args:
        solver: The LBM solver.

    Returns:
        True when any configured equilibrium is a ``MaxentEquilibrium``.
    """
    return any(
        isinstance(equilibrium, MaxentEquilibrium)
        for equilibrium in solver.equilibria.values()
    )
