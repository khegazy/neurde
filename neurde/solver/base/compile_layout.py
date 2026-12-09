# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Typed ``torch.compile`` layout metadata for solvers and learned LBM cores.

A model reports which kernels it compiled and by which arm. The rollout log reads that
record. The file is separate from the solvers because the LBM, the finite-volume solver
and surrogate solvers and the learned components all import it. It imports no solver, so
none of them creates an import cycle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

from neurde.logging import NeurdeProcessLog
from neurde.logging.log_tags import LogTag

type CompileArm = Literal[
    "finite_volume_kernels",
    "iterative_equilibrium",
    "full_step",
    "learned_equilibrium",
    "learned_stabilizer",
]
"""
Which way a model was compiled.

``finite_volume_kernels`` is the cached transform kernels of the finite-volume solver. The trial and
accept stages stay eager. ``iterative_equilibrium`` is the collide/advect split of an LBM
solver. The iterative equilibrium stays eager. ``full_step`` is the whole ``step`` of a
closed-form LBM solver or a surrogate. ``learned_equilibrium`` and ``learned_stabilizer``
are the network that a learned component holds, and nothing around it.
"""


@dataclass
class CompileLayout:
    """
    The record of which kernels a model compiled and which compile arm it used.

    A model's ``compile_core`` returns it. The model can be a solver, a stabilizer
    or a learned closure core. :func:`~neurde.solver.compile.compile_solver_step_kernel` keeps it
    on the model, and the rollout log reads it.

    Args:
        arm: The compile arm of the model.
        compiled: The names of the compiled methods or kernels, in the order reported.
    """

    arm: CompileArm
    compiled: list[str] = field(default_factory=list)


@runtime_checkable
class CompileLayoutHost(Protocol):
    """
    A module or solver that carries a compile layout.

    Attributes:
        compile_layout: The layout that ``compile_core`` returned, or ``None`` before
            the model compiled.
    """

    compile_layout: CompileLayout | None


def log_compile_layout(host: object, *, logger: NeurdeProcessLog | None = None) -> None:
    """
    Log how a host was compiled, when it was.

    The function logs nothing when *host* has no ``compile_layout`` or the layout is
    ``None``. A ``learned_stabilizer`` layout with no compiled names logs a warning. Any
    other layout logs its arm and its compiled names.

    Args:
        host: The object to report on. A ``CompileLayoutHost`` has a layout to log.
        logger: The log that receives the message. ``None`` uses the
            ``neurde.simulation`` log.
    """
    if not isinstance(host, CompileLayoutHost) or host.compile_layout is None:
        return
    layout = host.compile_layout
    log = logger or NeurdeProcessLog("neurde.simulation")
    if layout.arm == "learned_stabilizer" and not layout.compiled:
        log.warning(
            "%s learned stabilizer has no registered compile targets; "
            "forward stays eager (no full-module compile)",
            LogTag.NEURDE_COMPILE,
        )
        return
    log.info(
        "%s layout %s compiled=%s", LogTag.NEURDE_COMPILE, layout.arm, layout.compiled
    )


__all__ = [
    "CompileArm",
    "CompileLayout",
    "CompileLayoutHost",
    "log_compile_layout",
]
