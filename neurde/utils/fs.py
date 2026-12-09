# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Path helpers: coercion to ``Path``, user-path resolution and directory creation.

Campaigns, checkpoints and the IO code all use them, so they sit in the lowest layer.
Neurde code uses :class:`~pathlib.Path` and not ``os.path``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

type PathLike = str | Path


def as_path(value: PathLike) -> Path:
    """
    Coerce a ``str`` or a ``Path`` to a ``Path``, without resolving it.

    Args:
        value: The path as text or as an object.

    Returns:
        *value* itself when it is a ``Path``, otherwise ``Path(value)``.
    """
    return value if isinstance(value, Path) else Path(value)


def resolve_user_path(value: PathLike) -> Path:
    """
    Expand ``~`` in a path and resolve it, for a path from a user or a config.

    Args:
        value: The path as text or as an object.

    Returns:
        The absolute path with symbolic links resolved.
    """
    return as_path(value).expanduser().resolve()


def ensure_dir(path: PathLike) -> Path:
    """
    Create a directory and its parents if they do not exist.

    Args:
        path: The directory.

    Returns:
        The directory as a ``Path``.
    """
    out = as_path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def ensure_dirs(paths: Sequence[PathLike]) -> None:
    """
    Create each directory of a sequence, with its parents.

    Args:
        paths: The directories.
    """
    for path in paths:
        ensure_dir(path)
