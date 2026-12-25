# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Write ``index.csv`` beside the datasets of a case, one row for each identity key.

The index says which identity key holds which physics. A simulation directory is named by
the digest of its run. The path is ``{data_root}/{group}/{case_id}/{identity_key}``, so
the name says nothing. Each directory holds the case it ran with (``config.yaml``) and
the tiers it published (``manifest.yaml``). This module reads both and writes one row
per dataset to ``{data_root}/{group}/{case_id}/index.csv``.

The module rebuilds the file from the directories each time and never appends to it.
Parallel jobs cannot corrupt it, and it cannot go stale. The grid campaign
(``neurde.campaigns.grid.run``) calls it after its datasets exist. It is separate from
the manifest code because no run needs it. It also runs as a command::

    python -m neurde.io.dataset.index <data_root> [<data_root>/<group>/<case_id> ...]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Iterable, Mapping
from pathlib import Path

import yaml

from neurde.io.dataset.layout import FULL_TIER
from neurde.io.dataset.manifest import load_manifest, simulation_complete

INDEX_FILENAME = "index.csv"
CONFIG_FILENAME = "config.yaml"

ALWAYS_SHOWN = (
    "physics.parameters.",
    "discretization.spatial.grid",
    "discretization.temporal.grid",
    "collision.",
    "dtype",
)
"""
The prefixes of the dotted paths of the case leaves that every index lists.

An index lists any other leaf only when the datasets of the case differ in it.
"""


def _leaves(node: object, prefix: str = "") -> dict[str, object]:
    """Return the scalar leaves of a nested mapping, by dotted path."""
    if isinstance(node, Mapping):
        found: dict[str, object] = {}
        for key, value in node.items():
            found.update(_leaves(value, f"{prefix}{key}."))
        return found
    return {prefix.removesuffix("."): node}


def _cell(value: object) -> str:
    """Format one leaf as a CSV cell."""
    if value is None:
        return ""
    if isinstance(value, list) and all(not isinstance(v, list | dict) for v in value):
        return "x".join(str(v) for v in value)
    if isinstance(value, list | dict):
        return json.dumps(value, sort_keys=True)
    return str(value)


def _dataset_row(directory: Path) -> dict[str, object] | None:
    """Return the row of one simulation directory, or None without a config."""
    config_path = directory / CONFIG_FILENAME
    if not config_path.is_file():
        return None
    config = yaml.safe_load(config_path.read_text())
    row: dict[str, object] = _leaves(config.get("simulation", {}))
    row["dtype"] = (config.get("precision") or {}).get("dtype")
    manifest = load_manifest(directory)
    tiers = []
    if manifest is not None:
        if manifest.active.full is not None:
            tiers.append(FULL_TIER)
        tiers.extend(sorted(manifest.active.tiers, key=int))
    row["tiers"] = " ".join(tiers)
    row["complete"] = "yes" if simulation_complete(directory) else "no"
    return row


def write_index(case_dir: Path) -> Path | None:
    """
    Write ``index.csv`` for the datasets of one case.

    The file has one row per identity-key directory of *case_dir*. Its columns are the
    identity key, the case leaves that ``ALWAYS_SHOWN`` names, the leaves in which the
    datasets differ, then ``tiers`` and ``complete``.

    Args:
        case_dir: A ``{group}/{case_id}`` directory of datasets.

    Returns:
        The path of the file, or ``None`` when *case_dir* is not a directory or holds no
        dataset.
    """
    if not case_dir.is_dir():
        return None
    rows = {
        child.name: row
        for child in sorted(case_dir.iterdir())
        if child.is_dir() and (row := _dataset_row(child)) is not None
    }
    if not rows:
        return None
    leaves = sorted(
        {key for row in rows.values() for key in row} - {"tiers", "complete"}
    )
    shown = [
        key
        for key in leaves
        if key.startswith(ALWAYS_SHOWN)
        or len({_cell(row.get(key)) for row in rows.values()}) > 1
    ]
    header = ["identity_key", *shown, "tiers", "complete"]
    table = sorted(
        ([name, *(_cell(row.get(key)) for key in [*shown, "tiers", "complete"])])
        for name, row in rows.items()
    )
    path = case_dir / INDEX_FILENAME
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(table)
    return path


def case_directories(data_root: Path) -> list[Path]:
    """
    List the case directories under a data root.

    Args:
        data_root: The root of the datasets.

    Returns:
        The sorted ``{group}/{case_id}`` directories under *data_root*.
    """
    return sorted(
        case_dir
        for group in data_root.iterdir()
        if group.is_dir()
        for case_dir in group.iterdir()
        if case_dir.is_dir()
    )


def write_indices(case_dirs: Iterable[Path]) -> list[Path]:
    """
    Rewrite the index of each case directory that holds a dataset.

    Args:
        case_dirs: The case directories. The function writes each directory once.

    Returns:
        The paths of the files written.
    """
    written = (write_index(case_dir) for case_dir in dict.fromkeys(case_dirs))
    return [path for path in written if path is not None]


def main(argv: list[str] | None = None) -> None:
    """
    Write the indices that the command line names, and print their paths.

    A path that holds datasets directly is one case directory. Any other path is a data
    root.

    Args:
        argv: The command-line arguments. ``None`` reads ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="+", help="a data root, or case dirs")
    args = parser.parse_args(argv)
    for path in args.path:
        holds_datasets = any((c / CONFIG_FILENAME).is_file() for c in path.iterdir())
        for written in write_indices(
            [path] if holds_datasets else case_directories(path)
        ):
            print(written)


if __name__ == "__main__":
    main()
