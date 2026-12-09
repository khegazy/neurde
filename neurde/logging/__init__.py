# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Log tags, a colored console formatter and the process log of neurde.

The package offers the :class:`LogTag` console prefixes and the
:class:`NeurdeConsoleFormatter` with the functions that install it on the root handlers.
It offers :class:`NeurdeProcessLog` for models, solvers and components.
:class:`LoggerClass` serves training. The experiment trackers live in
``neurde.logging.trackers``.
"""

from neurde.logging.console_color import (
    NeurdeConsoleFormatter,
    apply_neurde_console_colors,
    apply_neurde_stdout_format,
    colorize_log_message,
    console_color_enabled,
)
from neurde.logging.experiment import LoggerClass
from neurde.logging.log_tags import LogTag
from neurde.logging.stdio import NeurdeProcessLog

__all__ = [
    "NeurdeConsoleFormatter",
    "NeurdeProcessLog",
    "LogTag",
    "LoggerClass",
    "apply_neurde_console_colors",
    "apply_neurde_stdout_format",
    "colorize_log_message",
    "console_color_enabled",
]
