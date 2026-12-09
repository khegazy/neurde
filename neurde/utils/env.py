# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Read an on/off environment variable the same way everywhere.

The flags of Neurde (``NEURDE_OFFLINE``, ``NEURDE_NVTX``, ``NEURDE_STRICT_DEV_PARTITION``,
``NEURDE_DISABLE_SIGNAL_HANDLER``) all go through `env_flag`. Each used to read its
variable its own way. One treated ``0`` as set, and another read only ``1``. This file is
separate so that `neurde.fields`, `neurde.context` and `neurde.utils` share one rule.
"""

from __future__ import annotations

import os

TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
FALSE_WORDS = frozenset({"", "0", "false", "no", "off"})


def env_flag(name: str) -> bool:
    """
    Read an environment variable as an on/off switch.

    Args:
        name: The name of the variable.

    Returns:
        True for ``1``, ``true``, ``yes`` or ``on`` in any case. False when the variable
        is unset, empty, ``0``, ``false``, ``no`` or ``off``.

    Raises:
        ValueError: If the variable has any other value. A misspelt switch must not read
            as off.
    """
    value = os.environ.get(name, "").strip().lower()
    if value in TRUE_WORDS:
        return True
    if value in FALSE_WORDS:
        return False
    raise ValueError(
        f"{name}={os.environ[name]!r} is not a switch: use one of "
        f"{sorted(TRUE_WORDS)} or {sorted(FALSE_WORDS - {''})}"
    )
