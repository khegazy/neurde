# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Format the table of a grid: the parameters, state and result of each point.

``format_table`` builds a markdown table for the console. ``write_results_csv`` writes
the same table as ``results.csv`` beside the manifest. This is a separate file because
``execute.py`` writes the table after each launch and ``run.py`` prints it for the
status. It is neither planning nor launching.
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path
from typing import Any

from neurde.campaigns.grid.manifest import GridManifest, PlannedPoint, PointState
from neurde.campaigns.grid.plan import grid_manifest_path
from neurde.campaigns.grid.schema import GridConfig

RESULTS_FILENAME = "results.csv"


def _names_datasets(manifest: GridManifest) -> bool:
    """Tell whether any point of *manifest* has a simulation directory."""
    return any(point.simulation_dir is not None for point in manifest.points)


def _rows(
    grid: GridConfig,
    manifest: GridManifest,
    state: Callable[[PlannedPoint], PointState],
) -> list[list[str]]:
    """Build the rows of the table, one for each point of *manifest*."""
    rows = []
    for point in manifest.points:
        result = point.result()
        metrics = {} if result is None else result.metrics
        dataset = (
            None if point.simulation_dir is None else Path(point.simulation_dir).name
        )
        cells: list[Any] = [
            point.id,
            *(point.params.get(name) for name in grid.parameter_names),
            state(point).value,
            *([dataset] if _names_datasets(manifest) else []),
            *(metrics.get(key) for key in grid.report),
        ]
        rows.append(["" if cell is None else str(cell) for cell in cells])
    return rows


def _header(grid: GridConfig, manifest: GridManifest) -> list[str]:
    """Build the header cells of the table."""
    dataset = ["identity_key"] if _names_datasets(manifest) else []
    return ["point", *grid.parameter_names, "state", *dataset, *grid.report]


def format_table(
    grid: GridConfig,
    manifest: GridManifest,
    state: Callable[[PlannedPoint], PointState],
) -> str:
    """
    Format the points of a grid as a markdown table.

    The columns are the point id, the parameter values, the state and the keys of
    ``grid.report``. A column ``identity_key`` follows the state when any point has a
    dataset. It holds the directory name of the dataset.

    Args:
        grid: The grid spec.
        manifest: The manifest of the grid.
        state: The function that gives the state of a point.

    Returns:
        The table, one row for each point, in the order of the design.
    """
    header = _header(grid, manifest)
    rows = _rows(grid, manifest, state)
    widths = [
        max(len(cell) for cell in column) for column in zip(header, *rows, strict=True)
    ]

    def line(cells: list[str]) -> str:
        padded = (cell.ljust(width) for cell, width in zip(cells, widths, strict=True))
        return "| " + " | ".join(padded) + " |"

    rule = "| " + " | ".join("-" * width for width in widths) + " |"
    return "\n".join([line(header), rule, *(line(row) for row in rows)])


def write_results_csv(
    grid: GridConfig,
    manifest: GridManifest,
    state: Callable[[PlannedPoint], PointState],
) -> Path:
    """
    Write the table of a grid as ``results.csv`` beside its manifest.

    An earlier file is replaced. The columns are those of :func:`format_table`.

    Args:
        grid: The grid spec.
        manifest: The manifest of the grid.
        state: The function that gives the state of a point.

    Returns:
        The path of the file written.
    """
    path = grid_manifest_path(grid).with_name(RESULTS_FILENAME)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(_header(grid, manifest))
        writer.writerows(_rows(grid, manifest, state))
    return path
