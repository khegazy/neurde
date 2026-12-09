# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The naming rule for the earlier frames of an input window.

``lag_label`` builds the key ``<name>_lag<k>`` and ``unlagged`` recovers the variable
behind it. The dataset, the scoped catalog and the surrogate solver share the rule. The
file imports nothing, so a merge into ``names`` would add its imports to the dataset.
"""

from __future__ import annotations

import re

_LAGGED = re.compile(r"^(?P<name>.+)_lag[1-9][0-9]*$")


def lag_label(name: str, lag: int) -> str:
    """
    Build the key of an earlier frame of a variable.

    Args:
        name: The name of the variable.
        lag: How many window frames before the current one.

    Returns:
        The key ``<name>_lag<lag>``.
    """
    return f"{name}_lag{lag}"


def unlagged(name: str) -> str:
    """
    Recover the variable behind the key of a window frame.

    Args:
        name: A variable name or a key built by ``lag_label``.

    Returns:
        The variable that the frame is an earlier copy of. Any other name is its own.
    """
    match = _LAGGED.match(name)
    return name if match is None else match["name"]


__all__ = ["lag_label", "unlagged"]
