# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``discretization`` attribute of a rollout file: write it, load it and read its grid.

`discretization_to_attr_text` and `discretization_from_attr_text` are the one encoding:
the JSON of ``DiscretizationConfig.to_attr_dict``. `write_discretization_attrs` stores it
on an HDF5 handle. `load_discretization_from_attrs` restores it, and
`read_discretization_spatial_grid` reads the spatial grid of a file on a best-effort
basis.

Several modules in `io`, `data` and `viz` use these functions, so they sit apart from
the writers. The writers of both backends and the readers of both use them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from neurde.config.common.discretization import DiscretizationConfig
from neurde.io.rollout.attrs import DISCRETIZATION_ATTR

if TYPE_CHECKING:
    from neurde.io.rollout.read.paths import RolloutHandle


def discretization_to_attr_text(discretization: DiscretizationConfig) -> str:
    """
    Encode a discretization as the text of the ``discretization`` file attribute.

    Args:
        discretization: The discretization.

    Returns:
        The JSON of its ``to_attr_dict()``.
    """
    return json.dumps(discretization.to_attr_dict())


def discretization_from_attr_text(raw: str | bytes) -> DiscretizationConfig:
    """
    Decode the text of the ``discretization`` file attribute.

    Args:
        raw: The JSON of the attribute, as text or as bytes.

    Returns:
        The discretization.
    """
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return DiscretizationConfig.from_attr_dict(json.loads(raw))


def write_discretization_attrs(
    handle: RolloutHandle, discretization: DiscretizationConfig
) -> None:
    """
    Store a discretization on the ``discretization`` attribute of a handle.

    Args:
        handle: The open rollout handle.
        discretization: The discretization.
    """
    handle.attrs[DISCRETIZATION_ATTR] = discretization_to_attr_text(discretization)


def load_discretization_from_attrs(handle: RolloutHandle) -> DiscretizationConfig:
    """
    Load the ``DiscretizationConfig`` from the ``discretization`` attribute of a handle.

    Args:
        handle: The open rollout handle. Its ``discretization`` attribute holds JSON, as
            text or as bytes.

    Returns:
        The discretization.
    """
    return discretization_from_attr_text(handle.attrs[DISCRETIZATION_ATTR])


def read_discretization_spatial_grid(path: Path) -> tuple[int, ...] | None:
    """
    Read the ``spatial.grid`` of a rollout file on a best-effort basis.

    The function returns `None` when the file lacks the attribute, when it cannot open
    the file or when the JSON is malformed. Use it in place of a parse of the attributes
    in Hydra or dataset code.

    Args:
        path: The rollout file.

    Returns:
        The cells along each axis, or `None`.
    """
    from neurde.io.rollout.read.file import open_rollout_file

    try:
        handle = open_rollout_file(path)
        try:
            if DISCRETIZATION_ATTR not in handle.attrs:
                return None
            disc = load_discretization_from_attrs(handle)
            grid = disc.spatial.grid
            if grid is None:
                return None
            return tuple(grid)
        finally:
            handle.close()
    except (OSError, KeyError, json.JSONDecodeError, TypeError, ValueError):
        return None
