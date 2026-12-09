# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Integer step gates that decide when a loop logs, samples or records.

The gates are a separate file because they take only integers and import nothing from
neurde. The simulation loop, the training loop and the video writer share them.
``neurde.config.components.runtime_logging`` keeps the ``every_n`` field that feeds them.
"""

from __future__ import annotations


def should_log_every_n_step(
    step: int,
    every_n: int,
    *,
    force_final: bool = False,
    skip_nonpositive: bool = False,
) -> bool:
    """
    Decide whether a modulo cadence fires at a step.

    Logging, heartbeats and CUDA sync sampling use this gate.

    Args:
        step: The step number.
        every_n: Cadence in steps. A value of 0 or less disables the gate. A value of 1
            fires at every step.
        force_final: If true, the gate fires between multiples of ``every_n`` too. A
            closing event that lands between multiples sets it.
        skip_nonpositive: If true, the gate never fires for ``step <= 0``, as the
            simulation statistics need.

    Returns:
        True when the gate fires at ``step``.
    """
    if every_n <= 0:
        return False
    if skip_nonpositive and step <= 0:
        return False
    if every_n == 1:
        return True
    if step % every_n == 0:
        return True
    return force_final


def should_record_every_n_step(
    step: int,
    every_n: int,
    *,
    burst: int = 1,
    always_first: bool = True,
    force_final: bool = False,
) -> bool:
    """
    Decide whether to record an accepted rollout step to disk.

    With ``burst > 1`` a save is the ``burst`` consecutive steps ending on a multiple of
    ``every_n`` (``io.save_burst``). The gate differs from
    :func:`should_log_every_n_step`. A value of ``every_n <= 1`` always records, because
    callers clamp ``io.save_every_n`` to at least 1.

    Args:
        step: The accepted step number. The first accepted step is 1.
        every_n: Save cadence in accepted steps (``io.save_every_n``).
        burst: Number of consecutive steps in one save, default 1 (``io.save_burst``).
        always_first: If true, step 1 records, so the first frame is not skipped when
            ``every_n > 1``.
        force_final: If true, the step records. The rollout loop sets it for the closing
            step before it exits.

    Returns:
        True when the step records.
    """
    if every_n <= 1:
        return True
    if force_final:
        return True
    if always_first and step == 1:
        return True
    return (-step) % every_n < burst
