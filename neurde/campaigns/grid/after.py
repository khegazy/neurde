# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Resolve the points that each point of a grid stage waits on.

The ``after`` entries of the stage state the dependencies: ``stage``, ``chain``,
``first_of``, ``link`` and ``link_dataset``. A missing or ambiguous match raises a
``ValueError``. This is a separate file because ``plan.py`` composes the points and
derives the grids, while this file reads only the manifests and the schema. Only
``plan.py`` imports it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from neurde.campaigns.grid.manifest import PlannedPoint, Predecessor
from neurde.campaigns.grid.schema import After, GridConfig
from neurde.io.dataset.layout import FULL_TIER, relative_slot_path


def _agree(a: Mapping[str, Any], b: Mapping[str, Any], keys: Sequence[str]) -> bool:
    """Tell whether *a* and *b* hold equal values for every key in *keys*."""
    return all(a[key] == b[key] for key in keys)


def predecessors(
    grid: GridConfig,
    points: Sequence[PlannedPoint],
    earlier: Mapping[str, Sequence[PlannedPoint]],
) -> list[list[Predecessor]]:
    """
    List what each point of a grid stage waits on.

    The result holds one list for each point, in the order of *points*, over every
    ``after`` entry of the grid. A ``stage`` entry that finds nothing to wait on is an
    error, because the inputs of the point do not exist. A ``stage`` entry whose
    ``first_of`` key has a previous value waits on nothing. The first value of a
    ``chain`` waits on nothing, and that is no error.

    An entry with a ``link`` or a ``link_dataset`` that finds several points is an
    error, because a run starts from one set of weights. A ``link_dataset`` entry whose
    points write no dataset is an error too. Each of these cases raises a
    ``ValueError``.

    Args:
        grid: The stage whose points are resolved.
        points: The points of ``grid``, in the order the stage lists them.
        earlier: The points of each stage planned before ``grid``, by stage name.

    Returns:
        One list of predecessors for each point of ``points``, in the same order.
    """
    return [
        [
            found
            for entry in grid.after
            for found in _resolve(entry, grid, point, points, earlier)
        ]
        for point in points
    ]


def _chain(
    grid: GridConfig, point: PlannedPoint, points: Sequence[PlannedPoint], key: str
) -> list[PlannedPoint]:
    """Return the point before *point* along *key*, or none for the first."""
    others = [name for name in grid.parameter_names if name != key]
    group = [p for p in points if _agree(p.params, point.params, others)]
    index = group.index(point)
    return group[index - 1 : index] if index else []


def _resolve(
    entry: After,
    grid: GridConfig,
    point: PlannedPoint,
    points: Sequence[PlannedPoint],
    earlier: Mapping[str, Sequence[PlannedPoint]],
) -> list[Predecessor]:
    """Resolve one ``after`` entry of *grid* for *point*."""
    if entry.chain is not None:
        waited = _chain(grid, point, points, entry.chain)
        stage = grid.name
    else:
        assert entry.stage is not None
        if entry.first_of is not None and _chain(grid, point, points, entry.first_of):
            return []
        stage = entry.stage
        candidates = earlier[stage]
        if entry.match is None:
            names = set(grid.parameter_names) & set(candidates[0].params)
        else:
            names = set(entry.match)
        waited = [
            p for p in candidates if _agree(p.params, point.params, sorted(names))
        ]
        if not waited:
            raise ValueError(
                f"stage {grid.name!r} point {point.params} waits on stage {stage!r} "
                f"for {sorted(names)}, and no point of it has those values"
            )
    linked = entry.link or entry.link_dataset
    if linked is not None and len(waited) > 1:
        raise ValueError(
            f"stage {grid.name!r} point {point.params} would receive {linked} "
            f"from {len(waited)} points of {stage!r} ({[p.params for p in waited]}): "
            "match more keys, or drop the link"
        )
    if entry.link_dataset is not None and any(p.simulation_dir is None for p in waited):
        raise ValueError(
            f"stage {grid.name!r} links the rollout of stage {stage!r}, whose points "
            "write no dataset"
        )
    return [
        Predecessor(
            stage=stage,
            point=p.id,
            run_dir=Path(p.run_dir).resolve().as_posix(),
            link=entry.link,
            dataset_path=None if p.simulation_dir is None else _rollout_file(p),
            link_dataset=entry.link_dataset,
        )
        for p in waited
    ]


def _rollout_file(point: PlannedPoint) -> str:
    """Where the point writes its rollout: its tier of its dataset."""
    assert point.simulation_dir is not None
    return (
        Path(point.simulation_dir) / relative_slot_path(point.tier or FULL_TIER)
    ).as_posix()
