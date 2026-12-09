# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The step cadence that validation, logging, checkpoints and memory reports share.

``StepCadence`` decides which global steps are due for an action that runs every
``every_n`` steps. It also reports the closing step that is owed when training stops
between two of them.

It is a separate file because four actions of the trainer share the one rule and
``tests/training/test_cadence.py`` tests it alone.
"""

from __future__ import annotations

from dataclasses import dataclass

from neurde.utils.cadence import should_log_every_n_step


@dataclass(frozen=True)
class StepCadence:
    """
    A step interval with a closing step for a stop between two multiples.

    A step is due every ``every_n`` global steps. An ``every_n`` of zero or less is
    never due.

    Args:
        every_n: The interval in global steps (``runtime_logging.every_n``).
    """

    every_n: int

    def due(self, global_step: int) -> bool:
        """
        Tell whether the action is due at a global step.

        Args:
            global_step: The global step that finished.

        Returns:
            True if the action is due.
        """
        return should_log_every_n_step(global_step, self.every_n)

    def closing_is_due(self, global_step: int) -> bool:
        """
        Tell whether training stopped between two periodic steps.

        Args:
            global_step: The global step at which training stopped.

        Returns:
            True if the step is positive and not a multiple of ``every_n``, so a closing
            run of the action is owed. It is False when ``every_n`` is zero or less.
        """
        if self.every_n <= 0 or global_step <= 0:
            return False
        return global_step % self.every_n != 0
