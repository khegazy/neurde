# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Paint the homogeneous isotropic turbulence state on a domain-decomposed grid.

The file builds the velocity by the Rogallo synthesis and the pressure by a Poisson
solve. It remaps the observables onto the rank-local LBM interior brick. The solver seeds the
populations later, with the analytic seed of the ``fneq_hit`` hook. The hook differentiates
the velocity that the solver hands it, by spectral differentiation. The synthesis and the
hook use mpi4py-fft slab or pencil transforms, and they never materialize global
Q-fields.

The case-specific physics lives here, in the group package. The generic FFT and remap
helpers are in :mod:`neurde.runtime.distributed.fft`. ``initialize.py`` loads this file
only for a multi-rank run, because the import needs ``mpi4py``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from mpi4py import MPI
from neurde.api.initialization import (
    InitializeContext,
    InitializeResult,
    non_equilibrium_from_strain,
)
from neurde.api.physics import constant_temperature
from neurde.api.runtime import (
    DistributedComplexFFT,
    local_fftfreq_grid,
    redistribute_from_lbm_brick,
    redistribute_to_lbm_brick,
    require_mpi4py_fft,
)
from neurde.api.solvers import KineticSolver
from simulations.homogeneous_isotropic_turbulence.checks import (
    check_synthesized_state,
)
from simulations.homogeneous_isotropic_turbulence.modes import rogallo_modes


def _fill_rogallo_spectral(
    u_hat_list: list[Any],
    *,
    fft: DistributedComplexFFT,
    u_rms: float,
    k0: float,
    seed: int,
) -> None:
    """Fill the spectral arrays of this rank with the Rogallo modes of its slab."""
    D = len(fft.global_shape)
    # DistArray.local_slice may prepend batch-like dims; take last D.
    spatial_slices = u_hat_list[0].local_slice()[-D:]
    k_comps, _ = local_fftfreq_grid(fft.global_shape, spatial_slices, dtype=np.float64)
    modes = rogallo_modes(k_comps, fft.global_shape, u_rms=u_rms, k0=k0, seed=seed)
    for component, u_hat in enumerate(u_hat_list):
        u_hat[...] = modes[component]


def _backward_velocity(
    fft: DistributedComplexFFT, u_hat_list: list[Any]
) -> tuple[list[np.ndarray], tuple[slice, ...]]:
    D = len(u_hat_list)
    real_list = []
    for c in range(D):
        u = fft.new_real_space()
        fft.backward(u_hat_list[c], u)
        real_list.append(np.array(u.real, dtype=np.float64, copy=True))
    slices = fft.new_real_space().local_slice()[-D:]
    return real_list, slices


def _rescale_ke(
    vel_comps: list[np.ndarray],
    *,
    u_rms: float,
    D: int,
    comm: MPI.Comm,
) -> list[np.ndarray]:
    local_sum = sum(float(np.sum(v**2)) for v in vel_comps)
    local_count = float(vel_comps[0].size)
    totals = np.array([local_sum, local_count], dtype=np.float64)
    comm.Allreduce(MPI.IN_PLACE, totals, op=MPI.SUM)
    K_actual = 0.5 * totals[0] / totals[1]
    K_target = (D / 2.0) * u_rms**2
    scale = math.sqrt(K_target / K_actual)
    return [v * scale for v in vel_comps]


def _pressure_poisson(
    fft: DistributedComplexFFT,
    vel_comps: list[np.ndarray],
    rho0: float,
) -> np.ndarray:
    D = len(vel_comps)
    # Forward transform of each ui*uj contribution accumulated in spectral space.
    # Work in spectral layout of a temporary transform of u0.
    u0 = fft.new_real_space()
    u0[:] = vel_comps[0]
    # Build S_hat on spectral grid of first forward
    # Allocate spectral accumulator via forward of zeros
    s_real = fft.new_real_space()
    s_real[:] = 0.0
    s_hat = fft.new_spectral()
    fft.forward(s_real, s_hat)
    s_hat[:] = 0.0

    k_comps, k_mag = local_fftfreq_grid(
        fft.global_shape, s_hat.local_slice()[-D:], dtype=np.float64
    )
    k_sq = k_mag**2

    for i in range(D):
        for j in range(i, D):
            prod = fft.new_real_space()
            # Remap: vel comps are in real layout matching real_slices —
            # they were taken from DistArray so shapes match new_real_space.
            prod[:] = vel_comps[i] * vel_comps[j]
            prod_hat = fft.new_spectral()
            fft.forward(prod, prod_hat)
            ki_kj = k_comps[i] * k_comps[j]
            factor = 1.0 if i == j else 2.0
            s_hat += factor * ki_kj * prod_hat

    k_sq_safe = np.where(k_sq > 0, k_sq, 1.0)
    dp_hat = fft.new_spectral()
    dp_hat[:] = -rho0 * s_hat / k_sq_safe
    # Zero mean mode if present on this rank.
    spec_slices = dp_hat.local_slice()[-D:]
    if all(int(s.start) <= 0 < int(s.stop) for s in spec_slices):
        local_zero = tuple(0 - int(s.start) for s in spec_slices)
        dp_hat[local_zero] = 0.0

    dp = fft.new_real_space()
    fft.backward(dp_hat, dp)
    return np.array(dp.real, dtype=np.float64, copy=True)


def _forward_velocity(
    fft: DistributedComplexFFT, vel_comps: list[np.ndarray]
) -> list[Any]:
    """
    Return the spectral layout of each velocity component.

    Each component is in the real layout.

    Returns:
        The spectral field of each component.
    """
    u_hat = []
    for component in vel_comps:
        u = fft.new_real_space()
        u[:] = component
        uh = fft.new_spectral()
        fft.forward(u, uh)
        u_hat.append(uh)
    return u_hat


def _spectral_strain(fft: DistributedComplexFFT, u_hat: list[Any]) -> np.ndarray:
    """Return S[a,b] on the real-space FFT layout, shape (D, D, *local)."""
    D = len(u_hat)
    S = np.zeros((D, D, *fft.new_real_space().shape), dtype=np.float64)
    dk = [2.0 * math.pi / n for n in fft.global_shape]
    k_comps, _ = local_fftfreq_grid(
        fft.global_shape, u_hat[0].local_slice()[-D:], dtype=np.float64
    )

    for alpha in range(D):
        for beta in range(alpha, D):
            tmp = fft.new_spectral()
            tmp[:] = (1j * dk[alpha] * k_comps[alpha]) * u_hat[beta]
            duB = fft.new_real_space()
            fft.backward(tmp, duB)
            if alpha == beta:
                S[alpha, beta] = duB.real
            else:
                tmp2 = fft.new_spectral()
                tmp2[:] = (1j * dk[beta] * k_comps[beta]) * u_hat[alpha]
                duA = fft.new_real_space()
                fft.backward(tmp2, duA)
                S[alpha, beta] = 0.5 * (duB.real + duA.real)
                S[beta, alpha] = S[alpha, beta]
    return S


def check_distributed_state(
    fft: DistributedComplexFFT,
    vel_comps: list[np.ndarray],
    density: np.ndarray,
    *,
    u_rms: float,
) -> None:
    """
    Reduce the numbers of the synthesized state over the ranks and check them.

    The numbers and the limits are those of the serial initializer. The divergence is
    the largest mode of ``div(u)`` with the unnormalized DFT, which the normalized
    transform of mpi4py-fft gives after a scale by the number of cells. Every rank calls
    the function, because the reductions are collective. A state that fails a limit
    raises ``ValueError`` on every rank.

    Args:
        fft: The transform of the grid. It gives the communicator and the layout.
        vel_comps: The part of each velocity component that this rank holds, in the real
            layout of ``fft``.
        density: The part of the density that this rank holds, in the same layout.
        u_rms: The rms of one velocity component of an isotropic field of the target
            energy.
    """
    D = len(vel_comps)
    comm = fft.comm
    u_hat = _forward_velocity(fft, vel_comps)
    k_comps, _ = local_fftfreq_grid(
        fft.global_shape, u_hat[0].local_slice()[-D:], dtype=np.float64
    )
    dk = [2.0 * math.pi / n for n in fft.global_shape]
    div_hat = sum(1j * dk[d] * k_comps[d] * u_hat[d] for d in range(D))
    n_cells = math.prod(fft.global_shape)

    extrema = np.array(
        [
            np.max(np.abs(div_hat), initial=0.0) * n_cells,
            -np.min(density, initial=np.inf),
        ]
    )
    comm.Allreduce(MPI.IN_PLACE, extrema, op=MPI.MAX)
    sums = np.array(
        [float(np.sum(v)) for v in vel_comps] + [float(np.sum(v**2)) for v in vel_comps]
    )
    comm.Allreduce(MPI.IN_PLACE, sums, op=MPI.SUM)
    count = float(n_cells)
    check_synthesized_state(
        max_divergence=float(extrema[0]),
        kinetic_energy=0.5 * float(np.sum(sums[D:])) / count,
        kinetic_target=(D / 2.0) * u_rms**2,
        mean_velocity=[float(s) / count for s in sums[:D]],
        component_rms=[math.sqrt(float(s) / count) for s in sums[D:]],
        target_rms=u_rms,
        min_density=-float(extrema[1]),
    )


def init_hit_distributed(
    solver: KineticSolver,
    ctx: InitializeContext,
    *,
    k0: float,
    seed: int,
    reference_density: float,
    rms_velocity: float,
    cs_squared: float,
) -> InitializeResult:
    """
    Paint the distributed homogeneous isotropic turbulence state.

    The result holds observables only, shaped for the LBM interior brick of this rank. The
    population corrector of the analytic cases is ``fneq_hit_distributed``, which
    ``fneq_hit`` calls on several ranks. A case with no corrector gets the consistent
    initialization. The function checks the synthesized state with the limits of the
    serial path, and a state that fails one raises ``ValueError``. The caller resolves the amplitude, the density and the sound speed from
    the ``initial_conditions`` block and the physics, the same way as for the serial
    path. The function raises ``ImportError`` through ``require_mpi4py_fft`` if
    mpi4py-fft is missing.

    Args:
        solver: The solver of the run. Its domain decomposition must be enabled.
        ctx: The initialize context of the case.
        k0: The peak wavenumber, an integer mode index.
        seed: The seed of the random phases.
        reference_density: The density around which the pressure fluctuation sits.
        rms_velocity: The total rms speed ``sqrt(<u_i u_i>)``, in the case's units.
        cs_squared: The squared sound speed of the equation of state, in the case's
            units.

    Returns:
        The initialize result with the painted observables.

    Raises:
        RuntimeError: If domain decomposition is not enabled.
    """
    require_mpi4py_fft()
    discretization = ctx.discretization
    N_simulations = ctx.N_simulations
    grid_shape = tuple(int(n) for n in discretization.spatial.require_grid())
    D = len(grid_shape)

    dd = solver.context.layout
    if not dd.enabled:
        raise RuntimeError("init_hit_distributed requires domain_decomposition.enabled")

    device = solver.numeric.device
    dtype = solver.numeric.dtype
    u_rms = rms_velocity / math.sqrt(D)

    fft = DistributedComplexFFT(grid_shape, dtype=np.complex128)
    comm = fft.comm

    # --- Rogallo in spectral space ---
    u_hat_list = [fft.new_spectral() for _ in range(D)]
    _fill_rogallo_spectral(u_hat_list, fft=fft, u_rms=u_rms, k0=k0, seed=seed)
    vel_comps, real_slices = _backward_velocity(fft, u_hat_list)
    vel_comps = _rescale_ke(vel_comps, u_rms=u_rms, D=D, comm=comm)

    # --- Pressure Poisson + density ---
    delta_p = _pressure_poisson(fft, vel_comps, reference_density)
    density_np = reference_density + delta_p / cs_squared

    check_distributed_state(fft, vel_comps, density_np, u_rms=u_rms)

    # --- Remap observables into LBM bricks ---
    vel_stack = np.stack(vel_comps, axis=0)  # (D, *fft_local)
    vel_brick = redistribute_to_lbm_brick(vel_stack, real_slices, dd, comm=comm)
    rho_brick = redistribute_to_lbm_brick(density_np, real_slices, dd, comm=comm)

    # --- Build populations only on the brick (GPU/CPU device) ---
    velocity = torch.as_tensor(vel_brick, device=device, dtype=dtype).unsqueeze(0)
    density = (
        torch.as_tensor(rho_brick, device=device, dtype=dtype).unsqueeze(0).unsqueeze(0)
    )

    temperature = constant_temperature(solver.physics, density)

    observables = {
        "density": density,
        "velocity": velocity,
        "temperature": temperature,
    }
    # Observable-only IC (docs/utils/normalization.qmd, "Initialization policy"): PHYSICAL
    # observables and nothing else. The solver converts them once and builds the
    # equilibrium; the Skordos correction comes from the population corrector.
    # The scale starts at BGK's 2, in a run whose collision declares it.
    mesoscopic = (
        {
            "entropic_scale": torch.full(
                (N_simulations, 1, *dd.local_grid), 2.0, dtype=dtype, device=device
            )
        }
        if solver.context.variables.catalog.get("entropic_scale", "mesoscopic")
        is not None
        else {}
    )
    fields = solver.make_fields(
        dists={}, mesoscopic=mesoscopic, observables=observables
    )
    return InitializeResult(fields=fields)


def fneq_hit_distributed(
    solver: KineticSolver, observables: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """
    Return the Skordos correction for the domain-decomposed HIT initial condition.

    The function moves the lattice-frame velocity of the bricks into the FFT layout,
    differentiates it spectrally, and moves the strain rate back. The solver calls the
    function after normalization, so the fields are already in the lattice frame and the
    strain rate is in lattice units, as it is on one rank.

    Args:
        solver: The solver of the run.
        observables: The lattice-frame observables of the brick of this rank, with
            ``velocity`` of shape ``(1, D, *brick)`` and ``density`` of shape
            ``(1, 1, *brick)``.

    Returns:
        ``{"F": f_neq}``.
    """
    velocity = observables["velocity"]
    dd = solver.context.layout
    D = velocity.shape[1]

    fft = DistributedComplexFFT(dd.global_grid, dtype=np.complex128)
    real_slices = fft.new_real_space().local_slice()[-D:]
    slab = redistribute_from_lbm_brick(
        velocity[0].detach().cpu().numpy().astype(np.float64),
        real_slices,
        dd,
        comm=fft.comm,
    )
    strain = _spectral_strain(fft, _forward_velocity(fft, list(slab)))
    brick = redistribute_to_lbm_brick(
        strain.reshape(D * D, *strain.shape[2:]), real_slices, dd, comm=fft.comm
    )
    strain_brick = torch.as_tensor(brick.reshape(D, D, *brick.shape[1:])).to(velocity)
    return {
        "F": non_equilibrium_from_strain(solver, observables["density"], strain_brick)
    }
