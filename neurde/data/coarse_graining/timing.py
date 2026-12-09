# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Wall-clock timers for the stages of a coarse-graining run.

``log_timing`` logs the start and the elapsed time of a stage. ``TimingStats`` adds up
the time of the steps inside a loop.

The pipeline and the store backends import them, so every backend writes the same log
format.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Generator
from contextlib import contextmanager

from neurde.logging import NeurdeProcessLog


def _format_timing_fields(fields: dict[str, object]) -> str:
    if not fields:
        return ""
    return " " + " ".join(f"{key}={value}" for key, value in fields.items())


@contextmanager
def log_timing(
    logger: NeurdeProcessLog,
    stage: str,
    *,
    level: int = logging.INFO,
    **fields: object,
) -> Generator[None, None, None]:
    """
    Log the elapsed wall time of a coarse-graining stage.

    The context manager logs a start line, runs the block, and logs a done line with the
    elapsed seconds. The done line appears also when the block raises.

    Args:
        logger: The logger that receives the lines.
        stage: Name of the stage.
        level: Logging level of both lines.
        **fields: Extra ``key=value`` pairs that both lines append.

    Yields:
        Nothing. The block of the ``with`` statement runs between the two log lines.
    """
    start = time.perf_counter()
    logger.log(level, "[coarse-grain] start %s%s", stage, _format_timing_fields(fields))
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.log(
            level,
            "[coarse-grain] done %s elapsed_s=%.3f%s",
            stage,
            elapsed,
            _format_timing_fields(fields),
        )


class TimingStats:
    """An accumulator of named wall-clock totals for the timings of a hot path."""

    def __init__(self) -> None:
        self._totals: dict[str, float] = {}

    @contextmanager
    def time(self, name: str) -> Generator[None, None, None]:
        """
        Add the wall time of a block to the total of ``name``.

        Args:
            name: Name of the total.

        Yields:
            Nothing. The block of the ``with`` statement is the timed block.
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - start)

    def add(self, name: str, elapsed_s: float) -> None:
        """
        Add a duration to the total of ``name``.

        Args:
            name: Name of the total.
            elapsed_s: Duration, in seconds.
        """
        self._totals[name] = self._totals.get(name, 0.0) + elapsed_s

    def get(self, name: str) -> float:
        """
        Return the total of ``name``.

        Args:
            name: Name of the total.

        Returns:
            The total, in seconds. A name never added has 0.
        """
        return self._totals.get(name, 0.0)

    def as_log_fields(self) -> str:
        """
        Format the totals for a log line.

        Returns:
            The totals as ``<name>_s=<seconds>``, sorted by name, separated by spaces.
        """
        return " ".join(
            f"{name}_s={elapsed:.3f}" for name, elapsed in sorted(self._totals.items())
        )
