# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
MPI self-test: the spectral FFT's real-space layout is remapped onto the LBM bricks.

Run from the repository root with two ranks (needs the ``spectral`` extra)::

    PYTHONPATH=. mpirun -np 2 python tests/distributed/spectral_fft_remap_selftest.py

Every rank fills its pencil of a distributed field with ``i + j + k`` (global cell
indices), remaps it onto its brick of the decomposition with
`redistribute_to_lbm_brick`, and checks each cell of the brick against the same formula.
The decomposition is the typed one the launcher builds (a `ProcessConfig` and a
`DomainDecompositionConfig` through `build_domain_decomposition`).

``--dry-run`` builds that decomposition for every rank of the mesh without MPI and checks
that the bricks tile the grid; it is what can be run where there is no ``mpirun``.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neurde.runtime.distributed.fft import (  # noqa: E402
    DistributedComplexFFT,
    redistribute_from_lbm_brick,
    redistribute_to_lbm_brick,
)
from neurde.runtime.distributed.layout import DomainDecomposition  # noqa: E402
from tests.support.contexts import sharded_domain  # noqa: E402

GRID = (32, 32, 32)


def decomposition(rank: int, mesh: Sequence[int]) -> DomainDecomposition:
    """*rank*'s brick of `GRID` cut along *mesh*, built from the typed configs."""
    return sharded_domain(GRID, mesh_shape=mesh, halo_width=0, periodic=True, rank=rank)


def expected_brick(domain: DomainDecomposition) -> np.ndarray:
    """``i + j + k`` over the global cells of *domain*'s brick."""
    axes = [
        np.arange(start, end)
        for start, end in zip(domain.global_start, domain.global_end, strict=True)
    ]
    return np.add.outer(np.add.outer(axes[0], axes[1]), axes[2]).astype(np.float64)


def dry_run(mesh: Sequence[int]) -> None:
    """Build every rank's decomposition and check the bricks tile the grid."""
    covered = np.zeros(GRID, dtype=np.int64)
    for rank in range(math.prod(mesh)):
        domain = decomposition(rank, mesh)
        assert domain.enabled and domain.mesh_shape == tuple(mesh)
        covered[domain.spatial_slice] += 1
        print(f"rank {rank}: brick {domain.global_start} -> {domain.global_end}")
    np.testing.assert_array_equal(covered, 1)
    print("dry run ok: typed decomposition built for every rank")


def main(mesh: Sequence[int]) -> None:
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == math.prod(mesh), f"needs {math.prod(mesh)} ranks"

    fft = DistributedComplexFFT(GRID)
    field = fft.new_real_space()
    window = field.local_slice()[-3:]
    starts = [int(s.start) for s in window]
    for index in np.ndindex(*field.shape[-3:]):
        field[index] = float(sum(starts[d] + index[d] for d in range(3)))
    local = np.array(field.real, copy=True)

    domain = decomposition(rank, mesh)
    brick = redistribute_to_lbm_brick(local, window, domain, comm=comm)

    np.testing.assert_allclose(brick, expected_brick(domain), atol=1e-9)

    # The inverse remap returns the FFT layout, with and without a channel axis.
    np.testing.assert_allclose(
        redistribute_from_lbm_brick(brick, window, domain, comm=comm), local, atol=1e-9
    )
    channels = np.stack([brick, -2.0 * brick])
    np.testing.assert_allclose(
        redistribute_from_lbm_brick(channels, window, domain, comm=comm),
        np.stack([local, -2.0 * local]),
        atol=1e-9,
    )
    print(f"rank {rank}: remap ok, brick={brick.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build the typed decomposition for every rank without MPI",
    )
    parser.add_argument(
        "--mesh",
        type=int,
        nargs=3,
        default=(2, 1, 1),
        help="the number of ranks along each axis of the bricks",
    )
    arguments = parser.parse_args()
    dry_run(arguments.mesh) if arguments.dry_run else main(arguments.mesh)
