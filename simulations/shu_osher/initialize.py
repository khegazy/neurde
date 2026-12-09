# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial state of the Shu-Osher shock tube, in one dimension.

The gas at ``x`` below 1 is the shocked state. The gas beyond it is at rest, with a sine
wave in the density. The state serves the finite-volume case ``default``.

The loader reads the initializers of the ``shu_osher`` cases from this file. The group
has one case, so the state is local to the group.
"""

import torch
from neurde.api.core import Fields
from neurde.api.initialization import InitializeContext, initializer, paint_observables
from neurde.api.solvers import KineticSolver


def shu_osher(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """
    Return the primitives of the Shu-Osher problem.

    The gas at ``x`` below 1 has ``rho = 3.857``, ``u = 2.629`` and ``p = 10.333``. The
    gas beyond it has ``rho = 1 + 0.2 sin(5 (x - 5))``, ``u = 0`` and ``p = 1``.

    Args:
        x: The cell centres along x, in the case's length units.

    Returns:
        A mapping with ``density``, ``velocity`` and ``pressure``, each shaped like
        ``x``.
    """
    d, dt = x.device, x.dtype
    rho = torch.where(
        x < 1.0,
        torch.tensor(3.857, device=d, dtype=dt),
        1.0 + 0.2 * torch.sin(5.0 * (x - 5.0)),
    )
    u = torch.where(
        x < 1.0,
        torch.tensor(2.629, device=d, dtype=dt),
        torch.tensor(0.0, device=d, dtype=dt),
    )
    p = torch.where(
        x < 1.0,
        torch.tensor(10.333, device=d, dtype=dt),
        torch.tensor(1.0, device=d, dtype=dt),
    )
    return {"density": rho, "velocity": u, "pressure": p}


@initializer("default")
def init_default(solver: KineticSolver, ctx: InitializeContext) -> Fields:
    """
    Paint the Shu-Osher problem.

    Args:
        solver: The solver that the state is painted for. It gives the physics, the grid
            and the precision.
        ctx: The case facts. They give the grid and ``N_simulations``.

    Returns:
        The fields of the initial state.
    """
    return paint_observables(solver, ctx, shu_osher)
