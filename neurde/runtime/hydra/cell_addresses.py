# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``cell: [i, j]`` form, which places something at the middle of a cell.

A position in a case is a distance from the corner of the box, in the case's length
units. So the middle of cell ``24`` of a lattice-unit case is ``24.5``. That number
suits a continuous quantity. It is unnatural for "the source in cell 24", which is how a
lattice case thinks of it. ``{cell: [24, 24]}`` states that. It holds the integer index
of the cell, whose middle ``((i + 1/2) * dx)`` is the position.

Compose turns the form into that position wherever the case states one. A source, an
obstacle's centre and the origin of a driven track are such places. So nothing
downstream knows the form exists, and the run records the position it ran with.

The file imports no torch, because it runs at compose. It is separate from
``compose.py``, its only importer, which calls :func:`resolve_cell_addresses` as one
finalize step.
"""

from __future__ import annotations

from collections.abc import Sequence

from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict

from neurde.config.simulation_models import SIMULATION_KEYS

ADDRESS_KEY = "cell"


def cell_size(cfg: DictConfig) -> float | None:
    """
    Return the length of one cell in the case's units.

    The length is ``resolution`` when the case states it. Otherwise it is the first
    entry of ``length`` divided by the first entry of ``grid``.

    Args:
        cfg: The composed root config.

    Returns:
        The cell length, or ``None`` when the case states none, as with a grid that
        comes from data.
    """
    spatial = OmegaConf.select(cfg, "discretization.spatial")
    if spatial is None:
        return None
    resolution = spatial.get("resolution")
    if resolution is not None:
        return float(resolution)
    grid, length = spatial.get("grid"), spatial.get("length")
    if grid and length:
        return float(length[0]) / float(grid[0])
    return None


def middle_of(cells: Sequence[float], dx: float) -> list[float]:
    """
    Return the position of the middle of a cell.

    Args:
        cells: The integer index of the cell on each axis.
        dx: Length of one cell in the case's units.

    Returns:
        The distance of the cell's middle from the corner of the box on each axis, in
        the case's length units.
    """
    return [(index + 0.5) * dx for index in cells]


def resolve_cell_addresses(cfg: DictConfig) -> None:
    """
    Replace every ``{cell: [...]}`` in the case by the position of that cell's middle.

    A mapping is a cell address only when ``cell`` is its one key. The function updates
    ``cfg.case`` in place, and only if something changed. It raises a ``ValueError`` if
    the case has a cell address and states no cell length, or if ``cell`` is not a list.

    Args:
        cfg: The composed root config.
    """
    dx = cell_size(cfg)

    def rewritten(node: object) -> object:
        if isinstance(node, dict):
            if set(node) == {ADDRESS_KEY}:
                if dx is None:
                    raise ValueError(
                        "a position given as `cell:` needs the case to state the length "
                        "of a cell (discretization.spatial.resolution, or length and grid)"
                    )
                cells = node[ADDRESS_KEY]
                if not isinstance(cells, list):
                    raise ValueError(
                        f"`cell:` is a list of cell indices, not {cells!r}"
                    )
                return list(middle_of(cells, dx))
            return {key: rewritten(value) for key, value in node.items()}
        if isinstance(node, list):
            return [rewritten(value) for value in node]
        return node

    for key in [key for key in cfg if key in SIMULATION_KEYS]:
        block = cfg._get_node(key)
        if not isinstance(block, DictConfig | ListConfig):
            continue
        plain = OmegaConf.to_container(block, resolve=False)
        resolved = rewritten(plain)
        if resolved != plain:
            with open_dict(cfg):
                cfg[key] = resolved


__all__ = ["ADDRESS_KEY", "cell_size", "middle_of", "resolve_cell_addresses"]
