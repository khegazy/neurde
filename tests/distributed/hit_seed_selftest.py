# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
MPI self-test: the distributed analytic seed of the HIT case is the Chapman-Enskog stress.

Run from the repository root with two ranks (needs the ``spectral`` extra)::

    PYTHONPATH=. mpirun -np 2 python tests/distributed/hit_seed_selftest.py

Each rank builds the case's solver on its brick of the typed decomposition, runs the
case's ``initialize`` hook and seeds the populations with the corrector that the hook
registers, as a run does. The bricks of ``F - Feq``, of the density and of the velocity
go to rank 0, which assembles the whole grid. There the correction must carry no mass
and no momentum, and its second moment must be ``-2 rho nu S``, with the strain rate
``S`` of ``strain_by_numpy_fft``, which shares no code with neurde. The same moment check holds for the serial initializer in
``tests/experiments/test_analytic_seed.py``.

The same case runs on one rank without decomposition, and its velocity, density and
correction must equal the ones that the ranks painted: the field depends on the seed and
the mode index, and on neither the number of ranks nor their layout.

``--variant SI_scaled`` states the case in a scaled SI unit system, so that the strain
rate of the case's units differs from the one of the lattice. ``--mesh 2 2 1`` cuts the
grid over four ranks, so that the bricks and the FFT layout differ in more than one
axis.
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

from neurde.config.run_models import NeurdeRunConfig  # noqa: E402
from neurde.initialization.context import InitializeContext  # noqa: E402
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.parameters import (  # noqa: E402
    WeaklyCompressibleFluidsPhysicsParameters,
)
from neurde.simulation.access import kinetic_solver_of  # noqa: E402
from neurde.solver.base import BaseSolver, KineticSolver  # noqa: E402
from tests.support.cases import (  # noqa: E402
    UNIT_VARIANTS,
    compose_case,
    load_case_initialize,
)
from tests.support.contexts import sharded_domain  # noqa: E402
from tests.support.solvers import fresh_solver_for  # noqa: E402
from tests.support.spectral import strain_by_numpy_fft  # noqa: E402

CASE = "homogeneous_isotropic_turbulence/Re-50k_Ma-1en1_3d"
GRID = (16, 16, 16)
TOLERANCE = 1e-9


def solver_on_brick(rank: int, mesh: Sequence[int], variant: str | None) -> BaseSolver:
    """The case's solver, in the unit system *variant*, on *rank*'s brick of *mesh*."""
    domain = sharded_domain(
        GRID, mesh_shape=mesh, halo_width=0, periodic=True, rank=rank
    )
    return fresh_solver_for(
        CASE,
        f"case.discretization.spatial.grid={list(GRID)}",
        domain=domain,
        world_size=math.prod(mesh),
        variant=variant,
    )


def composed_run(variant: str | None) -> NeurdeRunConfig:
    """The case in the unit system *variant*."""
    units = UNIT_VARIANTS[variant] if variant is not None else ()
    return compose_case(
        CASE, (*units, f"case.discretization.spatial.grid={list(GRID)}")
    )


def seeded(solver: KineticSolver, variant: str | None) -> tuple[np.ndarray, ...]:
    """The correction, the density and the velocity that *solver* seeds, as arrays."""
    run_cfg = composed_run(variant)
    with torch.no_grad():
        initial = load_case_initialize(run_cfg)(
            solver, InitializeContext.from_run(run_cfg)
        )
        assert initial.population_corrector is not None
        fields = solver.seed_populations_from_observables(
            initial.fields, population_corrector=initial.population_corrector
        )
    population = solver.physics.populations.populations[0]
    f_neq = fields.dists[population.label] - fields.dists[population.equilibrium]
    return (
        f_neq[0].numpy(),
        fields.observables["density"][0, 0].numpy(),
        fields.observables["velocity"][0].numpy(),
    )


def main(mesh: Sequence[int], variant: str | None) -> None:
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    world_size = math.prod(mesh)
    assert comm.Get_size() == world_size, f"needs {world_size} ranks"

    store = comm.bcast(tempfile.mkdtemp() if rank == 0 else None, root=0)
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{Path(store) / 'store'}",
        rank=rank,
        world_size=world_size,
    )
    try:
        solver = kinetic_solver_of(solver_on_brick(rank, mesh, variant))
        piece = seeded(solver, variant)
        links = solver.lattice.velocities.numpy()
        parameters = solver.context.physics_parameters_as(
            WeaklyCompressibleFluidsPhysicsParameters,
            reader="the distributed seed test",
        )
        viscosity = float(
            parameters.mach
            * math.sqrt(solver.lattice.reference_temperature)
            * GRID[0]
            / parameters.reynolds
        )
        window = tuple(solver.context.layout.spatial_slice)
    finally:
        dist.destroy_process_group()

    pieces = comm.gather((window, *piece), root=0)
    if rank != 0:
        return
    assert pieces is not None

    f_neq_global = np.zeros((links.shape[0], *GRID))
    density = np.zeros(GRID)
    velocity = np.zeros((len(GRID), *GRID))
    for window, f_part, rho_part, u_part in pieces:
        f_neq_global[(slice(None), *window)] = f_part
        density[window] = rho_part
        velocity[(slice(None), *window)] = u_part

    strain = strain_by_numpy_fft(velocity)
    stress = -2.0 * density * viscosity * strain
    first_moment = np.einsum("qa,qxyz->axyz", links, f_neq_global)
    second_moment = np.einsum("qa,qb,qxyz->abxyz", links, links, f_neq_global)

    scale = np.abs(stress).max()
    assert scale > 0.0
    mass = np.abs(f_neq_global.sum(axis=0)).max() / scale
    momentum = np.abs(first_moment).max() / scale
    stress_error = np.abs(second_moment - stress).max() / scale
    print(f"mass={mass:.2e} momentum={momentum:.2e} stress={stress_error:.2e}")
    assert mass <= TOLERANCE, "the correction carries mass"
    assert momentum <= TOLERANCE, "the correction carries momentum"
    assert stress_error <= TOLERANCE, "the second moment is not -2 rho nu S"

    # One rank, no decomposition: the same field, to roundoff.
    whole = kinetic_solver_of(
        fresh_solver_for(
            CASE,
            f"case.discretization.spatial.grid={list(GRID)}",
            variant=variant,
        )
    )
    f_neq_serial, density_serial, velocity_serial = seeded(whole, variant)
    for name, ranks, serial in (
        ("velocity", velocity, velocity_serial),
        ("density", density, density_serial),
        ("f_neq", f_neq_global, f_neq_serial),
    ):
        difference = np.abs(ranks - serial).max() / np.abs(serial).max()
        print(f"{name}: ranks against one rank {difference:.2e}")
        assert difference <= TOLERANCE, f"{name} depends on the number of ranks"
    print("distributed HIT seed ok")


def dry_run(mesh: Sequence[int], variant: str | None) -> None:
    """Build every rank's solver and the initialize context, without MPI."""
    from tests.support.externals import single_rank_process_group

    run_cfg = composed_run(variant)
    with single_rank_process_group():
        for rank in range(math.prod(mesh)):
            solver = solver_on_brick(rank, mesh, variant)
            assert solver.context.layout.enabled
    assert callable(load_case_initialize(run_cfg))
    print("dry run ok")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--variant", choices=sorted(UNIT_VARIANTS), default=None)
    parser.add_argument("--mesh", type=int, nargs=3, default=(2, 1, 1))
    arguments = parser.parse_args()
    if arguments.dry_run:
        dry_run(arguments.mesh, arguments.variant)
    else:
        main(arguments.mesh, arguments.variant)
