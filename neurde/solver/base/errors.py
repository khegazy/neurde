# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The errors that a family of solvers raises and the code of every family catches.

The file is separate from the solvers because the lattice Boltzmann solver raises the
error and the consistent initialization, which sits below the families, handles it.
Neither can import the other.
"""

from __future__ import annotations


class UnsettledStartError(RuntimeError):
    """
    The half step of the sources of a start has no fixed point on its populations.

    A source that reads the field of the populations it is written into, as the Powell
    source of the magnetohydrodynamics does, changes with its own half step. A start
    whose populations carry a large non-equilibrium part can make the passes alternate
    instead of shrinking.
    """


class IterationRefusedError(RuntimeError):
    """
    An iterate of the consistent initialization did not survive its step.

    The solver refuses the step of the iterate, the step returns populations that are
    not finite, or the populations cannot take the initial observables. The seed handles
    the error and leaves the equilibrium start.
    """


__all__ = ["IterationRefusedError", "UnsettledStartError"]
