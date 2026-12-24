# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Rename the ``case`` keys of dataset records and stored run configs.

Neurde reads ``simulation`` and ``simulation_name`` from a ``config.yaml``. A dataset or
a run directory written before that holds ``case`` and ``case_path``. This rewrites each
such file under the given directories, once. It is a script of its own so that the
library reads one spelling.

Usage: ``python scripts/rename_case_in_records.py [--dry-run] <directory>...``
"""

from __future__ import annotations

import argparse
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

RENAMED = {"case": "simulation", "case_path": "simulation_name"}
RECORDS = ("config.yaml", "resolved_config.yaml")
"""The dataset record, and the config that a run directory keeps for a resume."""


def rename(path: Path, *, dry_run: bool) -> bool:
    """
    Rewrite the old keys of one record.

    Args:
        path: The file.
        dry_run: Report the file and leave it as it is.

    Returns:
        ``True`` if the file holds an old key.
    """
    record = OmegaConf.load(path)
    if not isinstance(record, DictConfig) or not isinstance(
        record._get_node("case"), DictConfig
    ):
        return False
    if not dry_run:
        renamed = {
            RENAMED.get(str(key), str(key)): value
            for key, value in OmegaConf.to_container(record, resolve=False).items()
        }
        OmegaConf.save(OmegaConf.create(renamed), path)
    return True


def main() -> None:
    """Rewrite every record under the directories of the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    found = [
        path
        for directory in args.directories
        for name in RECORDS
        for path in sorted(directory.rglob(name))
        if rename(path, dry_run=args.dry_run)
    ]
    for path in found:
        print(path)
    print(f"{len(found)} file(s) {'to rewrite' if args.dry_run else 'rewritten'}")


if __name__ == "__main__":
    main()
