# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The LBM solver package: ``LBMSolver`` and ``calculator``, imported on first use."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import neurde.calculators as calculator
    from neurde.solver.lbm.solver import LBMSolver

__all__ = ["LBMSolver", "calculator"]


def __getattr__(name: str) -> object:
    if name == "LBMSolver":
        from neurde.solver.lbm.solver import LBMSolver

        return LBMSolver
    if name == "calculator":
        import neurde.calculators as calculator

        return calculator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
