# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Q-criterion and vorticity magnitude of a 3-D rollout, a pair of arrays a frame.

ParaView cannot read the compressed datasets of a rollout (its HDF5 library has no filter
plugins), and the Q-criterion is cheap in NumPy. The script therefore turns each frame into
two plain ``.npy`` files that ``scripts/gallery_pvbatch.py`` draws. It is a script and not
part of the package, because it serves the gallery pictures only.

    python scripts/gallery_q3d.py ROLLOUT.h5 --out DIR [--stride 1]

The velocity gradient is a periodic central difference with the cell as the unit of length.
The values are therefore in units of one over a lattice step. Only the ratio of Q to its own
maximum and the color scale of the vorticity enter the picture.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from neurde.io.rollout.read.grouped import GroupedRolloutReader
from neurde.viz.rollout.context import read_plot_time_axis


def periodic_difference(field: np.ndarray, axis: int) -> np.ndarray:
    """
    Take the central difference of a periodic field along one axis.

    Args:
        field: The values on the cells.
        axis: The axis to difference along.

    Returns:
        The derivative with the cell as the unit of length, in the shape of *field*.
    """
    return 0.5 * (np.roll(field, -1, axis) - np.roll(field, 1, axis))


def q_and_vorticity(velocity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the Q-criterion and the vorticity magnitude of a velocity field.

    Q is half of the squared norm of the rotation tensor minus half of the squared norm of the
    strain tensor. It is positive where rotation wins over strain.

    Args:
        velocity: The velocity, shape ``(3, nx, ny, nz)``.

    Returns:
        The Q-criterion and the vorticity magnitude, each of shape ``(nx, ny, nz)``.
    """
    grad = np.stack(
        [
            [periodic_difference(velocity[i], axis) for axis in range(3)]
            for i in range(3)
        ]
    )
    transpose = grad.transpose(1, 0, 2, 3, 4)
    strain = 0.5 * (grad + transpose)
    rotation = 0.5 * (grad - transpose)
    q = 0.5 * ((rotation**2).sum((0, 1)) - (strain**2).sum((0, 1)))
    vorticity = np.stack(
        [grad[2, 1] - grad[1, 2], grad[0, 2] - grad[2, 0], grad[1, 0] - grad[0, 1]]
    )
    return q, np.sqrt((vorticity**2).sum(0))


def main(argv: Sequence[str] | None = None) -> None:
    """
    Write ``Q_<n>.npy``, ``W_<n>.npy`` and ``meta.json`` for the frames of a rollout.

    Args:
        argv: The command line without the program name, or ``None`` for ``sys.argv``.
    """
    parser = argparse.ArgumentParser(
        description="Q-criterion and vorticity of a 3-D rollout as .npy files."
    )
    parser.add_argument("rollout", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=1, help="every n-th frame")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    with GroupedRolloutReader.open(args.rollout) as reader:
        times, time_label = read_plot_time_axis(reader)
        slots = reader.recorded_slots().tolist()[:: max(1, args.stride)]
        enstrophy = []
        for n, slot in enumerate(slots):
            velocity = np.stack(
                [reader.read_slab("velocity", slot, channel=c) for c in range(3)]
            ).astype(np.float64)
            q, vorticity = q_and_vorticity(velocity)
            np.save(args.out / f"Q_{n:05d}.npy", q.astype(np.float32))
            np.save(args.out / f"W_{n:05d}.npy", vorticity.astype(np.float32))
            enstrophy.append(float((vorticity**2).mean()))
    meta = {
        "frames": len(slots),
        "times": [float(times[s]) for s in slots],
        "time_label": time_label,
        "enstrophy": enstrophy,
        "peak_enstrophy_frame": int(np.argmax(enstrophy)),
    }
    (args.out / "meta.json").write_text(json.dumps(meta))
    print(
        f"wrote {len(slots)} frames, enstrophy peaks at frame {meta['peak_enstrophy_frame']}"
    )


if __name__ == "__main__":
    main()
