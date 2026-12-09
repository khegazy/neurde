# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The strict policy for the ``dev`` scratch partition of a ``Fields`` carrier.

The file holds the ``NEURDE_STRICT_DEV_PARTITION`` switch, its error and the assertions
that use it. The carrier and ``neurde.data.sample`` both call them. The file is separate
because it imports ``Fields`` only for typing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from neurde.utils.env import env_flag

if TYPE_CHECKING:
    from neurde.fields.carrier import Fields

__all__ = [
    "DevPartitionNonemptyError",
    "assert_dev_partition_empty",
    "dev_partition_strict",
    "maybe_assert_dev_partition_empty",
]

_STRICT_ENV = "NEURDE_STRICT_DEV_PARTITION"


class DevPartitionNonemptyError(RuntimeError):
    """The error for a non-empty ``dev`` partition under the strict policy."""


def dev_partition_strict() -> bool:
    """
    Tell whether the strict dev policy is on.

    Set ``NEURDE_STRICT_DEV_PARTITION=1`` for local checks. The default is off, so a full
    simulate run with scratch on the carrier still records the catalog fields.

    Returns:
        True if the environment switch is set.
    """
    return env_flag(_STRICT_ENV)


def assert_dev_partition_empty(fields: Fields) -> None:
    """
    Refuse to proceed when the dev partition is not empty.

    Use it in unit tests or strict local runs. It is not part of the default CI merge
    gate. A repository test greps for ``fields.dev`` instead.

    Args:
        fields: The carrier to check.

    Raises:
        DevPartitionNonemptyError: If ``fields.dev`` holds a leaf.
    """
    names = tuple(fields.dev)
    if not names:
        return
    listed = ", ".join(repr(name) for name in names)
    raise DevPartitionNonemptyError(
        "fields.dev must be empty while strict dev policy is enabled; "
        f"found {{{listed}}}. Promote scratch into variables() or solver "
        "state, or clear dev."
    )


def maybe_assert_dev_partition_empty(fields: Fields) -> None:
    """
    Call ``assert_dev_partition_empty`` only when the strict policy is on.

    The carrier calls it when it builds a recording snapshot. ``neurde.data.sample``
    calls it when it builds the buckets of a carrier.

    Args:
        fields: The carrier to check.
    """
    if dev_partition_strict():
        assert_dev_partition_empty(fields)
