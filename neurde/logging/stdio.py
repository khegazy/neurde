# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Bootstrap the root stderr logging and define the rank-aware process log.

:class:`NeurdeProcessLog` is the logger that models, solvers and components receive. The
io, simulation, solver, viz and trackers packages import it. This file is separate from
``console_color`` because it also depends on ``ProcessConfig``, and the color code has
no need of the process layout.
"""

from __future__ import annotations

import logging
import pprint
import sys
from collections.abc import Mapping
from types import TracebackType
from typing import TypedDict, Unpack

from neurde.logging.console_color import (
    NeurdeConsoleFormatter,
    apply_neurde_stdout_format,
)
from neurde.runtime.distributed.process import ProcessConfig

type ExcInfo = (
    bool
    | BaseException
    | tuple[type[BaseException], BaseException, TracebackType | None]
    | tuple[None, None, None]
)


class LogKwargs(TypedDict, total=False):
    """
    The keywords that the stdlib log methods accept besides the message.

    Attributes:
        exc_info: An exception, an ``exc_info`` tuple, or True for the exception being
            handled.
        stack_info: If True, the record gets the stack of the call.
        stacklevel: The number of stack frames to skip when the record names its caller.
        extra: A mapping whose keys become attributes of the record.
    """

    exc_info: ExcInfo | None
    stack_info: bool
    stacklevel: int
    extra: Mapping[str, object] | None


WORKER_RANK_MIN_LEVEL = logging.ERROR
"""The lowest level that a worker rank of a distributed run prints."""


class _DistributedMasterStdioFilter(logging.Filter):
    """
    Drop the records below ERROR on worker ranks when ``process_config`` is distributed.

    The filter sits on the root handlers, so records of child loggers that propagate get
    the rule of :class:`NeurdeProcessLog`. ERROR and higher records stay on every rank, so
    failures remain visible. A warning that every rank raises would print once for each
    rank, so WARNING and below print on the master only.
    """

    _neurde_marker = True

    def __init__(self, process_config: ProcessConfig) -> None:
        super().__init__()
        self._process_config = process_config

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= WORKER_RANK_MIN_LEVEL:
            return True
        pc = self._process_config
        if not pc.is_distributed:
            return True
        return pc.is_master


class NeurdeProcessLog:
    """
    The process logger that models, solvers and components receive.

    The log wraps a stdlib :class:`logging.Logger`. On a worker rank of a distributed run
    it emits ERROR and above. On the master rank it emits every level. Use :meth:`null`
    for a silent test double. Prefer this type to the raw stdlib logger at a construction
    site. Construction calls :meth:`ensure_root_stdio`.

    The classmethods :meth:`ensure_root_stdio` and :meth:`attach_rank_filter` set up the
    process-global state. DDP init and the train bootstrap call them before an instance
    exists.

    Args:
        name: The name of the stdlib logger.
        process_config: The process layout. ``None`` emits on every rank.
        enabled: If False, the log emits nothing and attaches no rank filter.
    """

    __slots__ = ("_inner", "_process_config", "_enabled")

    def __init__(
        self,
        name: str,
        process_config: ProcessConfig | None = None,
        *,
        enabled: bool = True,
    ) -> None:
        self.ensure_root_stdio()
        self._inner = logging.getLogger(name)
        self._process_config = process_config
        self._enabled = enabled
        if enabled:
            self.attach_rank_filter(process_config)

    @classmethod
    def ensure_root_stdio(cls) -> None:
        """
        Ensure the root logger has a neurde-formatted stderr handler.

        If the root logger has no handler, the method adds a stderr handler with the
        neurde console formatter and sets the root level to INFO. Otherwise it only
        refreshes the console formatting of the existing handlers. Repeated calls give
        the same result.
        """
        root = logging.getLogger()
        if not root.handlers:
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(
                NeurdeConsoleFormatter(
                    fmt="[%(asctime)s] %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                    stream=sys.stderr,
                )
            )
            root.addHandler(handler)
            root.setLevel(logging.INFO)
        else:
            apply_neurde_stdout_format()

    @classmethod
    def attach_rank_filter(
        cls,
        process_config: ProcessConfig | None,
    ) -> None:
        """
        Attach the filter that keeps WARNING and below on the master.

        Call it from process init, before models exist, and from construction. Each
        handler receives at most one neurde rank filter, so repeated calls are safe.

        Args:
            process_config: The process layout. ``None`` or a layout that is not
                distributed attaches nothing.
        """
        if process_config is None or not process_config.is_distributed:
            return
        root = logging.getLogger()

        def _has_rank_filter(handler: logging.Handler) -> bool:
            return any(
                getattr(f, "_neurde_marker", False) is True for f in handler.filters
            )

        filt = _DistributedMasterStdioFilter(process_config)
        for handler in root.handlers:
            if not _has_rank_filter(handler):
                handler.addFilter(filt)

    @classmethod
    def null(cls, name: str = "neurde.null") -> NeurdeProcessLog:
        """
        Return a process log that emits nothing and bootstraps nothing.

        Its logger is outside the ``logging`` hierarchy. The method constructs it
        directly. It does not fetch it by name, so silencing it cannot silence another
        logger that shares a prefix with ``name``.

        Args:
            name: The name of the detached logger.

        Returns:
            The silent process log.
        """
        obj = object.__new__(cls)
        inner = logging.Logger(name, level=logging.CRITICAL + 1)
        inner.addHandler(logging.NullHandler())
        inner.propagate = False
        obj._inner = inner
        obj._process_config = None
        obj._enabled = False
        return obj

    @property
    def name(self) -> str:
        """The name of the wrapped stdlib logger."""
        return self._inner.name

    def _emit(self, level: int) -> bool:
        if not self._enabled:
            return False
        pc = self._process_config
        if pc is None:
            return True
        if pc.is_distributed and not pc.is_master:
            return level >= WORKER_RANK_MIN_LEVEL
        return True

    def log(
        self, level: int, msg: str, *args: object, **kwargs: Unpack[LogKwargs]
    ) -> None:
        """
        Log a message at an explicit level if this process emits.

        Args:
            level: The stdlib numeric level.
            msg: The message, with ``%`` placeholders for ``args``.
            *args: The values of the placeholders.
            **kwargs: The stdlib keywords of :class:`LogKwargs`.
        """
        if self._emit(level):
            self._inner.log(level, msg, *args, **kwargs)

    def debug(self, msg: str, *args: object, **kwargs: Unpack[LogKwargs]) -> None:
        """
        Log a message at DEBUG if this process emits.

        Args:
            msg: The message, with ``%`` placeholders for ``args``.
            *args: The values of the placeholders.
            **kwargs: The stdlib keywords of :class:`LogKwargs`.
        """
        if self._emit(logging.DEBUG):
            self._inner.debug(msg, *args, **kwargs)

    def info(self, msg: str, *args: object, **kwargs: Unpack[LogKwargs]) -> None:
        """
        Log a message at INFO if this process emits.

        Args:
            msg: The message, with ``%`` placeholders for ``args``.
            *args: The values of the placeholders.
            **kwargs: The stdlib keywords of :class:`LogKwargs`.
        """
        if self._emit(logging.INFO):
            self._inner.info(msg, *args, **kwargs)

    def warning(self, msg: str, *args: object, **kwargs: Unpack[LogKwargs]) -> None:
        """
        Log a message at WARNING if this process emits.

        Args:
            msg: The message, with ``%`` placeholders for ``args``.
            *args: The values of the placeholders.
            **kwargs: The stdlib keywords of :class:`LogKwargs`.
        """
        if self._emit(logging.WARNING):
            self._inner.warning(msg, *args, **kwargs)

    def error(self, msg: str, *args: object, **kwargs: Unpack[LogKwargs]) -> None:
        """
        Log a message at ERROR if this process emits.

        Args:
            msg: The message, with ``%`` placeholders for ``args``.
            *args: The values of the placeholders.
            **kwargs: The stdlib keywords of :class:`LogKwargs`.
        """
        if self._emit(logging.ERROR):
            self._inner.error(msg, *args, **kwargs)

    def exception(self, msg: str, *args: object, **kwargs: Unpack[LogKwargs]) -> None:
        """
        Log a message at ERROR with the exception being handled, if this process emits.

        Args:
            msg: The message, with ``%`` placeholders for ``args``.
            *args: The values of the placeholders.
            **kwargs: The stdlib keywords of :class:`LogKwargs`.
        """
        if self._emit(logging.ERROR):
            self._inner.exception(msg, *args, **kwargs)

    def critical(self, msg: str, *args: object, **kwargs: Unpack[LogKwargs]) -> None:
        """
        Log a message at CRITICAL if this process emits.

        Args:
            msg: The message, with ``%`` placeholders for ``args``.
            *args: The values of the placeholders.
            **kwargs: The stdlib keywords of :class:`LogKwargs`.
        """
        if self._emit(logging.CRITICAL):
            self._inner.critical(msg, *args, **kwargs)

    def info_dict(self, heading: str, data: object, *, width: int = 96) -> None:
        """
        Log a heading on one line, then the data pretty-printed on the following lines.

        The call logs at INFO. The data prints with ``pprint``, with sorted dict keys.

        Args:
            heading: The first line.
            data: The object to print.
            width: The maximum line width of the printed data, in characters.
        """
        if not self._emit(logging.INFO):
            return
        body = pprint.pformat(data, width=width, sort_dicts=True, compact=False)
        self._inner.info("%s\n%s", heading, body)
