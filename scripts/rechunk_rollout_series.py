# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Rewrite the per-step series of rollout HDF5 files with blocks of time slots as chunks.

A rollout that an older Neurde wrote holds each value of a series, such as ``time/time_index``,
in a chunk of its own. A reader that scans such a series reads once for each step. This
script rewrites the series in place, one file after another, with the chunk shape that the
writer uses now. Run it once for each file, on the machine that holds the file, because
the first read of the series is the slow one.

Usage: ``python scripts/rechunk_rollout_series.py <rollout.h5> [<rollout.h5> ...]``.
The files must be closed. The old chunks stay in the file as unused space of 8 bytes for each
slot. Compact the file afterwards to reclaim it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from neurde.io.rollout.backends.hdf5.rechunk import rechunk_time_series


def main() -> None:
    """Rewrite the series of each file that the command line names."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+", type=Path, help="rollout HDF5 files")
    args = parser.parse_args()
    for path in args.files:
        count = rechunk_time_series(path, log=print)
        print(f"{path}: {count} series rewritten")


if __name__ == "__main__":
    main()
