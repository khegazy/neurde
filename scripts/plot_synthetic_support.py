#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Plot the states that a synthetic sampling profile draws.

The script reads the panel that ``neurde.apps.check check_synthetic=<path>`` writes, a
grouped rollout. It draws three panels: the temperature against the speed, the velocity
plane, and the histogram of the edge ratio of the closure. It needs the ``edge_ratio``
observable, which the panel holds when the reference closure states the edge of its
states.

It is a script and not part of the package because a person runs it by hand, as
``calibrate_synthetic_sampling.py`` does. The command is in
``docs/tutorials/random-pretraining.qmd``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Cells that the plot keeps, drawn without replacement. A panel holds one per grid cell.
MAX_POINTS = 500_000
# The ratios that mark where the labels steepen, as in configs/sampling/compressible_macroscopic_support.yaml.
EDGE_MARKS = (0.9, 0.99, 0.999)


def main() -> None:
    """Parse the command line, read the panel and write the figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "panel", type=Path, help="Rollout file written by check_synthetic."
    )
    parser.add_argument("output", type=Path, help="Path of the PNG to write.")
    args = parser.parse_args()

    with h5py.File(args.panel) as handle:
        temperature = handle["observables/temperature"][...].ravel()
        ratio = handle["observables/edge_ratio"][...].ravel()
        velocity = handle["observables/velocity"][...]
    components = velocity.reshape(velocity.shape[1], -1)
    keep = np.random.default_rng(0).permutation(temperature.size)[:MAX_POINTS]
    temperature, ratio, components = temperature[keep], ratio[keep], components[:, keep]
    speed = np.linalg.norm(components, axis=0)

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    counts = axes[0].hexbin(speed, temperature, gridsize=70, bins="log", mincnt=1)
    axes[0].set(xlabel="|u|", ylabel="T", title="temperature against speed")
    figure.colorbar(counts, ax=axes[0], label="cells")
    plane = axes[1].hexbin(
        components[0], components[1], gridsize=70, bins="log", mincnt=1
    )
    axes[1].set(xlabel="u_x", ylabel="u_y", title="velocity plane", aspect="equal")
    figure.colorbar(plane, ax=axes[1], label="cells")
    axes[2].hist(ratio, bins=100, range=(0.0, 1.0), log=True)
    for mark in EDGE_MARKS:
        axes[2].axvline(mark, color="k", lw=0.8, ls="--")
    share = ", ".join(f"{(ratio > mark).mean():.1%} > {mark}" for mark in EDGE_MARKS)
    axes[2].set(xlabel="edge ratio", ylabel="cells", title=share)
    figure.savefig(args.output, dpi=150)
    print(
        f"{ratio.size} cells, edge ratio {ratio.min():.4f} to {ratio.max():.4f}: {share}"
    )


if __name__ == "__main__":
    main()
