# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
MPI self-test: the distributed HIT state check reduces the numbers of the whole grid.

Run from the repository root with two ranks (needs the ``spectral`` extra)::

    PYTHONPATH=. mpirun -np 2 python tests/distributed/hit_state_check_selftest.py

The check of ``initialize_distributed`` hands six numbers to
``check_synthesized_state``: the largest mode of ``div(u)``, the kinetic energy, the mean
and the rms of each component, and the least density. The test paints a field that is not
divergence free, anisotropic, with a mean and a density below one, and cuts it over the
ranks. A stand-in for ``check_synthesized_state`` records the numbers. They must equal the
numbers that NumPy reads off the whole grid, which shares no code with the reductions.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from neurde.runtime.distributed.fft import DistributedComplexFFT  # noqa: E402
from simulations.homogeneous_isotropic_turbulence import (  # noqa: E402
    initialize_distributed as distributed,
)

GRID = (16, 16, 16)
U_RMS = 0.05
TOLERANCE = 1e-10


def global_fields() -> tuple[list[np.ndarray], np.ndarray]:
    """A velocity with divergence, a mean and unequal components, and a density."""
    x, y, z = np.indices(GRID, dtype=np.float64)
    n = GRID[0]
    velocity = [
        0.3 * np.sin(2 * math.pi * 2 * x / n) + 0.05,
        0.1 * np.cos(2 * math.pi * 3 * y / n + 0.4),
        0.2 * np.sin(2 * math.pi * (z + x) / n),
    ]
    density = 1.0 + 0.1 * np.cos(2 * math.pi * (x + 2 * y) / n)
    return velocity, density


def whole_grid_numbers(velocity: list[np.ndarray], density: np.ndarray) -> dict:
    """What NumPy reads off the whole grid: the quantities the check receives."""
    k = [np.fft.fftfreq(n, d=1.0 / n) for n in GRID]
    meshes = np.meshgrid(*k, indexing="ij")
    div_hat = sum(
        1j * (2 * math.pi / n) * meshes[d] * np.fft.fftn(velocity[d])
        for d, n in enumerate(GRID)
    )
    return {
        "max_divergence": float(np.abs(div_hat).max()),
        "kinetic_energy": 0.5 * float(np.mean(sum(v**2 for v in velocity))),
        "mean_velocity": [float(np.mean(v)) for v in velocity],
        "component_rms": [float(np.sqrt(np.mean(v**2))) for v in velocity],
        "min_density": float(density.min()),
    }


def main() -> None:
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    fft = DistributedComplexFFT(GRID, comm=comm)
    window = tuple(fft.new_real_space().local_slice()[-len(GRID) :])
    velocity, density = global_fields()

    recorded: dict = {}
    setattr(
        distributed,
        "check_synthesized_state",
        lambda **numbers: recorded.update(numbers),
    )
    distributed.check_distributed_state(
        fft,
        [np.ascontiguousarray(v[window]) for v in velocity],
        np.ascontiguousarray(density[window]),
        u_rms=U_RMS,
    )

    expected = whole_grid_numbers(velocity, density)
    assert expected["max_divergence"] > 1.0, "the field must have divergence"
    for name, value in expected.items():
        np.testing.assert_allclose(
            recorded[name], value, rtol=TOLERANCE, atol=TOLERANCE, err_msg=name
        )
    assert recorded["target_rms"] == U_RMS
    assert math.isclose(recorded["kinetic_target"], 1.5 * U_RMS**2, rel_tol=1e-15)
    if comm.Get_rank() == 0:
        print("distributed HIT state check ok", {k: recorded[k] for k in expected})


if __name__ == "__main__":
    main()
