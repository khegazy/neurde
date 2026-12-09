# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the LogTag enum of console prefixes and the constants derived from it.

The derived constants are the column width and the alert tags. The io, simulation and
logging packages all import this file, so it lives in the lowest layer that holds them.
"""

from __future__ import annotations

from enum import StrEnum


class LogTag(StrEnum):
    """
    The bracketed console prefix of one kind of log line, such as ``[rollout]``.

    A member is a ``str``, so it formats as its value.
    """

    ROLLOUT = "[rollout]"
    FINITE_VOLUME = "[finite_volume]"
    FINITE_VOLUME_REJECT = "[finite-volume-reject]"
    LBM = "[lbm]"
    RECORD = "[record]"
    SIM_STATS = "[sim-stats]"
    TRAIN = "[train]"
    NEURDE_COMPILE = "[neurde-compile]"
    NAN_CHECK = "[nan-check]"

    @property
    def prefix(self) -> str:
        """The tag plus a trailing space, for ``%``-style log prefixes."""
        return f"{self} "


ALERT_LOG_TAGS: frozenset[LogTag] = frozenset(
    {LogTag.FINITE_VOLUME_REJECT, LogTag.NAN_CHECK}
)

# Statistics component namespace head -> family tag (``component_log_tag`` bridge).
_COMPONENT_FAMILY_TAGS: dict[str, LogTag] = {
    "lbm": LogTag.LBM,
    "finite_volume": LogTag.FINITE_VOLUME,
}

FAMILY_LOG_TAGS: tuple[str, ...] = tuple(tag.value for tag in LogTag)
LOG_TAG_COLUMN_WIDTH: int = max(len(tag.prefix) for tag in LogTag)


def log_tag_for_component_family(family: str) -> LogTag | str:
    """
    Map the family of a statistics component to its tag.

    Args:
        family: The head of a statistics component namespace, such as ``lbm``.

    Returns:
        The :class:`LogTag` of ``lbm`` or ``finite_volume``. Any other family gives the string
        ``[family]``.
    """
    known = _COMPONENT_FAMILY_TAGS.get(family)
    if known is not None:
        return known
    return f"[{family}]"


LogTagLike = LogTag | str

__all__ = [
    "ALERT_LOG_TAGS",
    "FAMILY_LOG_TAGS",
    "LOG_TAG_COLUMN_WIDTH",
    "LogTag",
    "LogTagLike",
    "log_tag_for_component_family",
]
