#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The consistent initial populations over real ranks (CPU + gloo).

Run from the repo root so ``import neurde`` resolves::

    torchrun --nproc_per_node=2 tests/distributed/consistent_seed_selftest.py

The lattice Boltzmann solver of ``testing/minimal_weakly`` is built on each rank's brick of
a 2 by 1 mesh, and once on the whole grid. The iteration steps the decomposed solver, with a
real halo exchange, and reduces its residual and the inner products of its mixer over the
ranks. The seed on each brick must be the brick of the seed on the whole grid, every rank
must take the same number of steps, and the ranks together must hold the mass of the whole
grid. Exits 0 on success and raises on a failed assertion.
"""

from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist
from neurde.initialization.context import InitializeContext
from neurde.runtime.distributed.domain import slice_collection_to_local_domain
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base.consistent_seed import ConsistentSeed
from tests.support.cases import compose_case, load_case_initialize
from tests.support.contexts import sharded_domain
from tests.support.solvers import fresh_solver_for, solver_default_dtype

CASE = "testing/minimal_weakly"
GRID = (32, 32)
MESH = (2, 1)
AMPLITUDE = 0.5
"""
The random part of the velocity, as a fraction of its largest value.

It differs from brick to brick, so that a rank that kept its own residual or its own
mixing weights would differ from the others.
"""
BAND = 4
"""The largest wavenumber of the random part, a resolved eighth of the grid."""
OVERRIDES = (
    f"case.discretization.spatial.grid={list(GRID)}",
    "++case.physics.parameters.reynolds=20000",
)


def band_limited(shape: torch.Size, dtype: torch.dtype) -> torch.Tensor:
    """A random field of unit peak whose wavenumbers are at most `BAND`, the same on
    every rank."""
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(7), dtype=dtype)
    modes = torch.fft.fftn(noise, dim=(-2, -1))
    k = torch.fft.fftfreq(GRID[0], d=1.0 / GRID[0])
    keep = (torch.hypot(k[:, None], k[None, :]) <= BAND) & (
        k[:, None] ** 2 + k[None, :] ** 2 > 0
    )
    field = torch.fft.ifftn(modes * keep.to(dtype), dim=(-2, -1)).real
    return field / field.abs().max()


def _check(rank: int, world_size: int) -> None:
    assert world_size == MESH[0] * MESH[1], "the mesh needs two ranks"
    run_cfg = compose_case(CASE, OVERRIDES)
    domain = sharded_domain(
        GRID, mesh_shape=MESH, halo_width=1, periodic=True, rank=rank
    )
    brick = kinetic_solver_of(fresh_solver_for(CASE, *OVERRIDES, domain=domain))
    whole = kinetic_solver_of(fresh_solver_for(CASE, *OVERRIDES))

    with torch.no_grad(), solver_default_dtype(brick):
        observables = load_case_initialize(run_cfg)(
            whole, InitializeContext.from_run(run_cfg)
        ).fields
        velocity = observables.observables["velocity"]
        observables.observables["velocity"] = (
            velocity
            + AMPLITUDE
            * velocity.abs().max()
            * (band_limited(velocity.shape, velocity.dtype))
        )
        reference = whole.seed_populations_from_observables(observables)
        local = brick.seed_populations_from_observables(
            observables.replace(
                observables=slice_collection_to_local_domain(
                    observables.observables, domain, len(GRID)
                )
            )
        )
        distributed = ConsistentSeed(brick)
        distributed.settle(local)
        alone = ConsistentSeed(whole)
        alone.settle(reference)

    start, end = domain.global_start, domain.global_end
    window = tuple(slice(lo, hi) for lo, hi in zip(start, end))
    expected = reference.dists["F"][(slice(None), slice(None), *window)]
    torch.testing.assert_close(local.dists["F"], expected, rtol=0.0, atol=1e-10)
    assert float((local.dists["F"] - expected).abs().max()) < 1e-10

    steps: list[int] = [0] * world_size
    dist.all_gather_object(steps, distributed.iterations)
    assert len(set(steps)) == 1, f"the ranks took different steps: {steps}"
    assert distributed.converged and abs(steps[0] - alone.iterations) <= 1, (
        steps,
        alone.iterations,
    )

    mass = torch.tensor([float(local.dists["F"].sum())], dtype=torch.float64)
    dist.all_reduce(mass)
    torch.testing.assert_close(
        mass, torch.tensor([float(reference.dists["F"].sum())], dtype=torch.float64)
    )
    if rank == 0:
        print(
            f"ranks agree: {steps[0]} steps against {alone.iterations} on the whole grid"
        )


def _main() -> None:
    if "RANK" not in os.environ:
        print(
            "This script must be launched with torchrun, e.g.\n"
            "  torchrun --nproc_per_node=2 tests/distributed/consistent_seed_selftest.py",
            file=sys.stderr,
        )
        raise SystemExit(2)
    dist.init_process_group(backend="gloo", init_method="env://")
    try:
        _check(int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]))
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _main()
