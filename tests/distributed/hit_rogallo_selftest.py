# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
MPI self-test: the distributed Rogallo initial condition has the target kinetic energy.

Run from the repository root with two ranks (needs the ``spectral`` extra)::

    PYTHONPATH=. mpirun -np 2 python tests/distributed/hit_rogallo_selftest.py

The case's own ``initialize`` hook (the public one a simulation calls) is run on each
rank's solver, built on that rank's brick of the typed decomposition, and the
velocity it paints must have the kinetic energy the case's turbulent Mach number
states (``K = D / 2 * u_rms^2``) and no mean, summed over the ranks.

``--dry-run`` composes the case, builds every rank's typed decomposition and the
solver on the first brick, and builds the hook's context, without MPI and without
calling the hook.
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neurde.initialization.context import InitializeContext  # noqa: E402
from neurde.physics_schemes.base.freestream import freestream_speed  # noqa: E402
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from simulations.homogeneous_isotropic_turbulence import checks  # noqa: E402
from tests.support.cases import compose_case, load_case_initialize  # noqa: E402
from tests.support.contexts import sharded_domain  # noqa: E402
from tests.support.externals import single_rank_process_group  # noqa: E402
from tests.support.solvers import fresh_solver_for  # noqa: E402

CASE = "homogeneous_isotropic_turbulence/Re-50k_Ma-1en1_3d"
GRID = (32, 32, 32)
OVERRIDES = (f"case.discretization.spatial.grid={list(GRID)}",)
MESH = (2, 1, 1)
WORLD_SIZE = 2
DIMENSIONS = 3
KE_TOLERANCE = 1e-10
MEAN_TOLERANCE = 1e-8


def solver_on_brick(rank: int) -> BaseSolver:
    """The case's solver on *rank*'s brick of the typed decomposition."""
    domain = sharded_domain(
        GRID, mesh_shape=MESH, halo_width=0, periodic=True, rank=rank
    )
    return fresh_solver_for(CASE, *OVERRIDES, domain=domain, world_size=WORLD_SIZE)


def dry_run() -> None:
    """Build everything the MPI run builds, short of the hook and the transforms."""
    run_cfg = compose_case(CASE, OVERRIDES)
    with single_rank_process_group():
        for rank in range(WORLD_SIZE):
            solver = solver_on_brick(rank)
            domain = solver.context.layout
            assert domain.enabled and domain.mesh_shape == MESH
            print(f"rank {rank}: brick {domain.global_start} -> {domain.global_end}")
    assert callable(load_case_initialize(run_cfg))
    assert InitializeContext.from_run(run_cfg).discretization is not None
    print("dry run ok: typed decomposition, solver and initialize context built")


def target_kinetic_energy(solver: BaseSolver) -> float:
    """``D / 2 * u_rms^2`` for the turbulent Mach number the case states."""
    speed = freestream_speed(kinetic_solver_of(solver).physics)
    u_rms = float(speed) / math.sqrt(DIMENSIONS)
    return DIMENSIONS / 2.0 * u_rms**2


def main(argv: Sequence[str] = ()) -> None:
    del argv
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == WORLD_SIZE, f"needs {WORLD_SIZE} ranks"

    # The solver's reductions need a group; rank 0 names a store every rank can
    # reach.
    store = comm.bcast(tempfile.mkdtemp() if rank == 0 else None, root=0)
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{Path(store) / 'store'}",
        rank=rank,
        world_size=WORLD_SIZE,
    )
    # The initializer checks the synthesized state; a stand-in records that it did.
    checked: list[dict] = []
    setattr(
        checks, "check_synthesized_state", lambda **numbers: checked.append(numbers)
    )
    try:
        solver = solver_on_brick(rank)
        run_cfg = compose_case(CASE, OVERRIDES)
        with torch.no_grad():
            fields = load_case_initialize(run_cfg)(
                kinetic_solver_of(solver), InitializeContext.from_run(run_cfg)
            ).fields
        velocity = fields.observables["velocity"][0].numpy()
    finally:
        dist.destroy_process_group()

    totals = np.array(
        [float(np.sum(velocity**2)), float(velocity[0].size)], dtype=np.float64
    )
    comm.Allreduce(MPI.IN_PLACE, totals, op=MPI.SUM)
    kinetic = 0.5 * totals[0] / totals[1]
    target = target_kinetic_energy(solver)
    if rank == 0:
        print(f"K_actual={kinetic:.6e} K_target={target:.6e}")
    np.testing.assert_allclose(kinetic, target, rtol=KE_TOLERANCE)
    assert len(checked) == 1, "the initializer must check the state once"
    assert checked[0]["kinetic_target"] == target
    assert checked[0]["min_density"] > 0.0

    for component, values in enumerate(velocity):
        mean = np.array([float(np.sum(values)), float(values.size)])
        comm.Allreduce(MPI.IN_PLACE, mean, op=MPI.SUM)
        assert abs(mean[0] / mean[1]) < MEAN_TOLERANCE, f"mean u[{component}]"
    if rank == 0:
        print("distributed Rogallo KE/mean ok")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build the decomposition, solver and context without MPI",
    )
    arguments = parser.parse_args()
    dry_run() if arguments.dry_run else main()
