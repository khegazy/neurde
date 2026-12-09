# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Compile a built model according to the layout of its solver family.

Each solver family states which part of it compiles and what stays eager. This file
turns that layout into a compiled model. Torch is imported lazily so that a lightweight
CLI that imports ``neurde`` does not pay for it. The file is separate from
``neurde/solver/base`` because the training code and ``neurde.build_model`` import it, and
a solver does not.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from neurde import DistributedNeurdeModel
    from neurde.logging import NeurdeProcessLog
    from neurde.solver.base import BaseSolver


def ensure_torch_runtime(physics_dtype: torch.dtype) -> None:
    """
    Set the float32 matmul precision of the process for a run.

    The function imports torch itself, not at package import. Networks run their float32
    matmuls in TF32 (``high``). The moments of a float32 run are matmuls too. TF32
    rounds their products to 10 bits, a relative error of 5e-4 in every momentum. That
    error gives a different flow and is not noise. A float32 run therefore takes
    ``highest``.

    Args:
        physics_dtype: The dtype of the run's physics. ``torch.float32`` selects
            ``highest``.
    """
    import torch

    torch.set_float32_matmul_precision(
        "highest" if physics_dtype == torch.float32 else "high"
    )


def compile_solver_step_kernel(
    compile_target: DistributedNeurdeModel | BaseSolver,
) -> bool:
    """
    Compile what a solver or a learned component compiles of itself.

    The function sets the matmul precision of the process and records the layout that
    the component reports. A model that compiles nothing of its own returns ``False``.
    The caller then compiles the whole model.

    Args:
        compile_target: The model, or the solver it holds. A learned component compiles
            its core, and the rest of it stays eager.

    Returns:
        ``True`` when the solver or learned component compiled its own core, else
        ``False``.
    """
    from neurde.simulation.access import solver_of
    from neurde.solver.base import KineticSolver
    from neurde.solver.base.learned import LearnedComponent

    core = solver_of(compile_target)
    ensure_torch_runtime(core.numeric.dtype)

    # `KineticSolver` and `LearnedComponent`, not every solver: each says what it
    # compiles (`compile_core`); the rest of a learned component stays eager.
    if isinstance(core, KineticSolver | LearnedComponent):
        core.compile_layout = core.compile_core()
        return True
    return False


def apply_model_compile(
    model: DistributedNeurdeModel,
    *,
    logger: NeurdeProcessLog | None = None,
) -> None:
    """
    Apply ``torch.compile`` to a built model.

    The function compiles the solver step kernel or, failing that, the full module. It
    also sets ``compile_active`` on the solver and logs the compile layout. A caller
    that runs ``torchinfo.summary`` builds the model with ``compile=False``. It prints
    the summary on the eager module and then calls this function. Dynamo then does not
    specialize to the probe shapes, such as batch 1 against the training batch, or
    per-cell MLP rows against lattice basis rows.

    Args:
        model: The built model.
        logger: The log that receives the layout message. ``None`` uses the
            ``neurde.simulation`` log.
    """
    from neurde.simulation.access import solver_of
    from neurde.solver.base.compile_layout import log_compile_layout

    compile_target = solver_of(model)
    if not compile_solver_step_kernel(compile_target):
        model.compile()
    compile_target.compile_active = True
    log_compile_layout(compile_target, logger=logger)
