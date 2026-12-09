# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Console lines for the namespaced components of the simulation statistics.

A component name has the form ``<family>.<label>``. The functions split the name and log
tagged blocks whose body lines align at ``LOG_TAG_COLUMN_WIDTH``.

The rollout telemetry, the loop, the statistics, the FLOP counter and the finite_volume
diagnostics import them. The file is separate from ``neurde.logging`` because the
component name format belongs to the simulation statistics.
"""

from __future__ import annotations

from neurde.logging.log_tags import (
    LOG_TAG_COLUMN_WIDTH,
    LogTag,
    LogTagLike,
    log_tag_for_component_family,
)
from neurde.logging.stdio import NeurdeProcessLog


def component_family(component: str) -> str:
    """
    Return the family head of a component name.

    The family is the text before the first dot. A name with no dot is its own family,
    as it is its own label (:func:`component_label`).

    Args:
        component: The component name, such as ``flops.collision/F/kbc``.

    Returns:
        The family.
    """
    head, _dot, _tail = component.partition(".")
    return head


def component_label(component: str) -> str:
    """
    Return the label of a component name.

    Args:
        component: The component name.

    Returns:
        The text after the first dot. A name with no dot is its own label.
    """
    _head, dot, tail = component.partition(".")
    return tail if dot else component


def component_log_tag(component: str) -> LogTag | str:
    """
    Return the log tag of the family of a component.

    Args:
        component: The component name.

    Returns:
        The known tag of the family, or the family in square brackets.
    """
    return log_tag_for_component_family(component_family(component))


def log_tag_prefix(tag: LogTagLike) -> str:
    """
    Return a tag followed by one space.

    Args:
        tag: The tag.

    Returns:
        The tag unchanged when it ends with a space.
    """
    return tag if tag.endswith(" ") else f"{tag} "


def _tag_body_pad(tag: LogTagLike) -> str:
    """Pad after a tag so the first body line starts at the column width."""
    prefix = log_tag_prefix(tag)
    return " " * max(0, LOG_TAG_COLUMN_WIDTH - len(prefix))


def log_tagged_block(
    logger: NeurdeProcessLog,
    tag: LogTagLike,
    lines: list[str],
    *,
    warning: bool = False,
) -> None:
    """
    Log a tagged block of lines, aligned at ``LOG_TAG_COLUMN_WIDTH``.

    Args:
        logger: The process logger.
        tag: The tag at the start of the first line.
        lines: The body lines. The first follows the tag and the rest are indented. An
            empty list logs nothing.
        warning: Whether to log at WARNING and not at INFO. Trial rejects under
            ``LogTag.FINITE_VOLUME_REJECT`` use it.
    """
    if not lines:
        return
    emit = logger.warning if warning else logger.info
    emit("%s%s%s", log_tag_prefix(tag), _tag_body_pad(tag), lines[0])
    for line in lines[1:]:
        emit("%s%s", " " * LOG_TAG_COLUMN_WIDTH, line)


def log_component_summary(
    logger: NeurdeProcessLog,
    component: str,
    lines: list[str],
) -> None:
    """
    Log the rollout-average summary lines of one component.

    Args:
        logger: The process logger.
        component: The component name. Its family selects the tag.
        lines: The summary lines. An empty list logs nothing.
    """
    if not lines:
        return
    log_tagged_block(logger, component_log_tag(component), lines)


__all__ = [
    "component_family",
    "component_label",
    "component_log_tag",
    "log_component_summary",
    "log_tag_prefix",
    "log_tagged_block",
]
