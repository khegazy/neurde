# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Color console log lines by neurde tag and by WARNING and higher level.

The ``stdio`` and ``experiment`` modules install the formatter on the root handlers.
``neurde.runtime.launch`` calls :func:`apply_neurde_stdout_format`. This file is separate
from ``stdio`` because it needs only colorama and ``log_tags``, while ``stdio`` also
imports ``ProcessConfig`` from ``neurde.runtime``.

Importing the module runs ``colorama.init()``.
"""

from __future__ import annotations

import copy
import logging
import os
import re
import sys
from typing import Literal, TextIO

from colorama import Fore, Style
from colorama import init as colorama_init

from neurde.logging.log_tags import ALERT_LOG_TAGS, LogTag

colorama_init()

_TAG_PREFIX_RE = re.compile(r"^(\[[^\]]+\]\s*)")

# Known rollout / IO / debug prefixes used across simulate and train.
_TAG_COLORS: dict[str, str] = {
    LogTag.TRAIN.value: Fore.YELLOW + Style.BRIGHT,
    LogTag.ROLLOUT.value: Fore.CYAN + Style.BRIGHT,
    LogTag.RECORD.value: Fore.MAGENTA,
    LogTag.LBM.value: Fore.YELLOW,
    LogTag.SIM_STATS.value: Fore.LIGHTBLUE_EX,
    LogTag.NEURDE_COMPILE.value: Fore.BLUE + Style.BRIGHT,
    LogTag.FINITE_VOLUME.value: Fore.GREEN,
    LogTag.FINITE_VOLUME_REJECT.value: Fore.RED + Style.BRIGHT,
    LogTag.NAN_CHECK.value: Fore.RED + Style.BRIGHT,
}

# WARNING+ lines with alert tags use the tag color for the full message.
_TAG_ALERT_LINES = frozenset(tag.value for tag in ALERT_LOG_TAGS)

_LEVEL_NAME_COLORS: dict[int, str] = {
    logging.WARNING: Fore.YELLOW,
    logging.ERROR: Fore.RED,
    logging.CRITICAL: Fore.RED + Style.BRIGHT,
}


def console_color_enabled(stream: TextIO | None = None) -> bool:
    """
    Tell whether the console stream takes ANSI colors.

    Args:
        stream: The console stream to test. ``None`` selects ``sys.stderr``.

    Returns:
        False if ``NO_COLOR`` is set. Otherwise, if ``NEURDE_LOG_COLOR`` is set, True
        unless it is ``0``, ``false``, ``False``, ``no`` or ``off``. Otherwise True if
        the stream is a TTY.
    """
    if os.environ.get("NO_COLOR") is not None:
        return False
    forced = os.environ.get("NEURDE_LOG_COLOR")
    if forced is not None:
        return forced not in ("0", "false", "False", "no", "off")
    target = stream if stream is not None else sys.stderr
    return bool(getattr(target, "isatty", lambda: False)())


def colorize_log_message(message: str, levelno: int = logging.INFO) -> str:
    """
    Color the ``[tag]`` prefix of a message and emphasize WARNING and higher levels.

    A known tag gets its own color. At WARNING and above, a message with an alert tag
    (see ``ALERT_LOG_TAGS``) takes the tag color on the whole line. Any other message of
    that level colors the text after the tag by level, or the whole line if it has no
    known tag. WARNING is yellow, ERROR is red and CRITICAL is bright red. A lower level
    leaves the text after the tag uncolored.

    Args:
        message: The log message, with or without a leading ``[tag]``.
        levelno: The stdlib numeric level of the record.

    Returns:
        The message with ANSI escape codes, or unchanged if nothing applies.
    """
    reset = Style.RESET_ALL
    match = _TAG_PREFIX_RE.match(message)
    if match:
        prefix = match.group(1)
        tag = prefix.strip()
        tag_color = _TAG_COLORS.get(tag)
        rest = message[match.end() :]
        if tag_color:
            if levelno >= logging.WARNING and tag in _TAG_ALERT_LINES:
                return f"{tag_color}{message}{reset}"
            level_color = _LEVEL_NAME_COLORS.get(levelno, "")
            if levelno >= logging.WARNING and level_color:
                return f"{tag_color}{prefix}{reset}{level_color}{rest}{reset}"
            return f"{tag_color}{prefix}{reset}{rest}"

    level_color = _LEVEL_NAME_COLORS.get(levelno, "")
    if level_color and levelno >= logging.WARNING:
        return f"{level_color}{message}{reset}"
    return message


def _colorize_level_token(formatted: str, levelname: str, levelno: int) -> str:
    if levelno < logging.WARNING:
        return formatted
    color = _LEVEL_NAME_COLORS.get(levelno, "")
    if not color:
        return formatted
    token = f"[{levelname}]"
    if token not in formatted:
        return formatted
    reset = Style.RESET_ALL
    return formatted.replace(token, f"{color}{token}{reset}", 1)


class NeurdeConsoleFormatter(logging.Formatter):
    """
    A log formatter that colors the neurde tags and the WARNING and higher levels.

    The formatter decides once, at construction, whether to color.
    :func:`apply_neurde_console_colors` decides again for a formatter that already
    exists. Colored output replaces the ``[levelname]`` token of a WARNING or higher
    record with a colored one.

    Args:
        fmt: The stdlib format string. ``None`` selects the stdlib default.
        datefmt: The ``strftime`` format of the time, or ``None`` for the stdlib
            default.
        style: The style of ``fmt``: ``%``, ``{`` or ``$``.
        stream: The stream whose TTY state decides the color. ``None`` selects
            ``sys.stderr``.
    """

    def __init__(
        self,
        fmt: str | None = None,
        datefmt: str | None = None,
        style: Literal["%", "{", "$"] = "%",
        *,
        stream: TextIO | None = None,
    ) -> None:
        super().__init__(fmt=fmt, datefmt=datefmt, style=style)
        self._stream = stream
        self._color_enabled = console_color_enabled(stream)

    def format(self, record: logging.LogRecord) -> str:
        """
        Format a record, with colors when the console takes them.

        Args:
            record: The record to format. The method does not change it.

        Returns:
            The formatted text, colored if color is enabled.
        """
        if not self._color_enabled:
            return super().format(record)
        colored = copy.copy(record)
        colored.msg = colorize_log_message(record.getMessage(), record.levelno)
        colored.args = ()
        text = super().format(colored)
        return _colorize_level_token(text, record.levelname, record.levelno)


def _formatter_spec(
    formatter: logging.Formatter | None,
) -> tuple[str | None, str | None]:
    if formatter is None:
        return None, None
    fmt = getattr(formatter, "_fmt", None)
    datefmt = getattr(formatter, "datefmt", None)
    return fmt, datefmt


NEURDE_CONSOLE_FMT = "[%(asctime)s] %(message)s"
NEURDE_CONSOLE_DATEFMT = "%Y-%m-%d %H:%M:%S"


def apply_neurde_stdout_format(stream: TextIO | None = None) -> None:
    """
    Give the root stream handlers the neurde console layout and colors.

    Each root handler that is a stream handler and not a ``FileHandler`` gets a
    :class:`NeurdeConsoleFormatter` with ``NEURDE_CONSOLE_FMT`` and
    ``NEURDE_CONSOLE_DATEFMT``. Repeated calls give the same result.

    Args:
        stream: Change only the handlers that write to this stream. ``None`` changes
            every root stream handler.
    """
    target_stream = stream if stream is not None else sys.stderr
    apply_neurde_console_colors(stream=target_stream)
    root = logging.getLogger()
    for handler in root.handlers:
        if isinstance(handler, logging.FileHandler):
            continue
        if not isinstance(handler, logging.StreamHandler):
            continue
        handler_stream = getattr(handler, "stream", None)
        if stream is not None and handler_stream is not target_stream:
            continue
        handler.setFormatter(
            NeurdeConsoleFormatter(
                fmt=NEURDE_CONSOLE_FMT,
                datefmt=NEURDE_CONSOLE_DATEFMT,
                stream=handler_stream or target_stream,
            )
        )


def apply_neurde_console_colors(stream: TextIO | None = None) -> None:
    """
    Replace the formatters of the root stream handlers by coloring ones.

    A handler that is a ``FileHandler`` stays as it is. A new formatter keeps the format
    and date format of the old one. A formatter that already colors only refreshes its
    color setting. Repeated calls give the same result.

    Args:
        stream: Change only the handlers that write to this stream. ``None`` changes
            every root stream handler.
    """
    target_stream = stream if stream is not None else sys.stderr
    root = logging.getLogger()
    for handler in root.handlers:
        if isinstance(handler, logging.FileHandler):
            continue
        if not isinstance(handler, logging.StreamHandler):
            continue
        handler_stream = getattr(handler, "stream", None)
        if handler_stream is not target_stream and stream is not None:
            continue
        existing = handler.formatter
        if isinstance(existing, NeurdeConsoleFormatter):
            existing._color_enabled = console_color_enabled(
                handler_stream or target_stream
            )
            continue
        fmt, datefmt = _formatter_spec(existing)
        handler.setFormatter(
            NeurdeConsoleFormatter(
                fmt=fmt,
                datefmt=datefmt,
                stream=handler_stream or target_stream,
            )
        )
