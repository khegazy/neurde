# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The one place where a test takes a track out of the library registry again.

``register_track`` adds a track to a process-wide registry and neurde has no call that
removes it. A test that registers a track must leave the registry as it found it, so the
suite can run in one process.
"""

from __future__ import annotations

from neurde.config import tracks


def forget_library_track(tag: str) -> None:
    """
    Remove a track that a test registered from the library registry.

    Args:
        tag: The name that the track registered under.
    """
    tracks._LIBRARY.pop(tag, None)  # noqa: SLF001
