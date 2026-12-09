# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Paint the initial state of the homogeneous isotropic turbulence (HIT) cases.

One initializer, ``init_hit``, serves the cases ``Re-50k_Ma-1en1`` and
``Re-50k_Ma-1en1_3d``. ``init_hit_forced`` serves the two forced 3D cases.
``init_compressible_hit`` serves the decaying compressible cases. A case's
Reynolds and Mach numbers reach them through the physics, not through the case id. The
state is a divergence-free velocity field with a Passot-Pouquet energy spectrum, the
pressure of the Poisson equation, the density of the isothermal equation of state and a
Skordos non-equilibrium correction.

The loader imports this file for the group. The distributed variant is in
``initialize_distributed.py``, which this file loads only for a multi-rank run. The
serial path then never imports ``mpi4py``.
"""

from __future__ import annotations

import importlib.util
import math
import types
from collections.abc import Mapping
from pathlib import Path

import torch
from neurde.api.core import Fields
from neurde.api.evaluation import strain_rate_tensor
from neurde.api.initialization import (
    InitialConditions,
    InitializeContext,
    initializer,
    non_equilibrium_from_strain,
    paint_observables,
    reference_state,
)
from neurde.api.physics import constant_temperature, freestream_speed, lattice_variance
from neurde.api.runtime import local_fftfreq_grid
from neurde.api.solvers import KineticSolver
from simulations.homogeneous_isotropic_turbulence.checks import (
    check_synthesized_state,
)
from simulations.homogeneous_isotropic_turbulence.modes import synthesize_velocity


def _hit_uses_distributed_ic(solver: KineticSolver) -> bool:
    """
    Tell whether the distributed (mpi4py-fft) HIT initial condition applies.

    The function reads solver attributes only, so the serial CPU path never imports
    ``mpi4py``.

    Args:
        solver: The solver of the run.

    Returns:
        ``True`` when domain decomposition is enabled and more than one rank is active.
    """
    dd = solver.context.layout
    return dd.enabled and solver.process_config.world_size > 1


def _load_initialize_distributed() -> types.ModuleType:
    """
    Load the sibling ``initialize_distributed.py``.

    The loading works when the loader imports this file dynamically.

    Returns:
        The loaded module.

    Raises:
        ImportError: If Python cannot build a module spec for the file.
    """
    path = Path(__file__).resolve().parent / "initialize_distributed.py"
    name = "neurde_hit_initialize_distributed"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(
            "cannot load the distributed homogeneous isotropic turbulence initial "
            f"condition module from {path}"
        )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
#  Wavenumber grid (dimension-generic)
# ---------------------------------------------------------------------------


def _build_wavenumber_grid(
    grid_shape: tuple[int, ...], device: torch.device, dtype: torch.dtype
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """
    Return the integer wavenumber arrays of a periodic domain in D dimensions.

    The arrays are those of ``local_fftfreq_grid`` on the whole grid, in the FFT order
    ``[0, 1, 2, ..., N/2-1, -N/2, ..., -1]``.

    Args:
        grid_shape: The number of cells along each axis, ``(nx, ny)`` or
            ``(nx, ny, nz)``.
        device: The device of the result.
        dtype: The floating-point type of the result.

    Returns:
        The D wavenumber tensors, each of shape ``grid_shape``, with the integer mode
        index along one axis, and the magnitude ``|k|``, shape ``grid_shape``.
    """
    components, magnitude = local_fftfreq_grid(
        grid_shape, tuple(slice(0, n) for n in grid_shape)
    )
    return (
        [torch.from_numpy(c).to(device=device, dtype=dtype) for c in components],
        torch.from_numpy(magnitude).to(device=device, dtype=dtype),
    )


# ---------------------------------------------------------------------------
#  Pressure Poisson solve (dimension-generic)
# ---------------------------------------------------------------------------


def _pressure_poisson_solve(
    velocity: torch.Tensor,
    rho0: torch.Tensor | float,
    grid_shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Solve the incompressible pressure Poisson equation spectrally.

    For incompressible flow the pressure is not an independent initial condition. The
    velocity field determines it up to a constant (report Sec. B.1 and B.2). The
    divergence of the momentum equation with ``div(u) = 0`` gives the Poisson equation::

        nabla^2 p = -rho_0 * (d_i u_j)(d_j u_i)
                  = -rho_0 * d_i d_j (u_i u_j)     [for div-free u]

    In Fourier space (report Sec. B.4)::

        delta_p_hat(k) = -rho_0 * k_i k_j * FT(u_i u_j)(k) / k^2    for k != 0
        delta_p_hat(0) = 0    (zero-mean pressure fluctuation)

    The ratio ``k_i k_j / k^2`` is dimensionless and the same for physical and for
    integer wavenumbers, so the function uses the integer mode indices.

    This step is critical for the LBM. The finite sound speed ``cs = 1/sqrt(3)``
    supports acoustic waves. A uniform density, which skips this step, creates an
    unbalanced force. The force radiates sound of amplitude about ``rho_0 * u_rms^2``.
    That sound contaminates the pressure spectra for many sound-crossing times (report
    Sec. B.3 and B.7; [@Yu2005]).

    Args:
        velocity: The real-space velocity, shape ``(1, D, *grid_shape)``.
        rho0: The reference density.
        grid_shape: The number of cells along each axis.
        device: The device of the result.
        dtype: The floating-point type of the result.

    Returns:
        The zero-mean pressure fluctuation, shape ``(1, 1, *grid_shape)``.
    """
    D = len(grid_shape)
    u = velocity[0]  # (D, *grid_shape)

    k_components, k_mag = _build_wavenumber_grid(grid_shape, device, dtype)
    k_sq = k_mag**2

    # FFT spatial dimensions
    fft_dims = list(range(D))

    # --- Form symmetric tensor u_i u_j and FFT (report Sec. B.5, step 1-3) ---
    # Contract S(k) = k_i k_j FT(u_i u_j) exploiting symmetry (factor 2
    # for off-diagonal terms).
    S_hat = torch.zeros(grid_shape, device=device, dtype=torch.complex128)
    for i in range(D):
        for j in range(i, D):
            uiuj_hat = torch.fft.fftn(u[i] * u[j], dim=fft_dims)
            ki_kj = k_components[i] * k_components[j]
            factor = 1.0 if i == j else 2.0
            S_hat = S_hat + factor * ki_kj * uiuj_hat

    # --- Solve: delta_p_hat = -rho0 * S_hat / k^2 (report Sec. B.5, step 5) ---
    k_sq_safe = torch.where(k_sq > 0, k_sq, torch.ones_like(k_sq))
    dp_hat = -rho0 * S_hat / k_sq_safe

    # Zero mean (free constant chosen so <rho> = rho0; report Sec. B.4)
    dp_hat.view(-1)[0] = 0.0  # index (0, 0, ..., 0)

    # --- Inverse FFT (report Sec. B.5, step 6) ---
    delta_p = torch.fft.ifftn(dp_hat, dim=fft_dims).real.to(dtype)

    # Shape: (1, 1, *grid_shape)
    return delta_p.unsqueeze(0).unsqueeze(0)


# ---------------------------------------------------------------------------
#  Main entry point
# ---------------------------------------------------------------------------


class HitIC(InitialConditions):
    """The spectrum's peak and the random phases of the synthesised velocity."""

    # The peak wavenumber of the spectrum, an integer mode index.
    k0: int = 4
    # The seed of the random phases.
    random_seed: int = 42


def _state_scales(solver: KineticSolver, ic: HitIC) -> tuple[float, float, float]:
    """
    Return the density, the total rms speed and the squared sound speed of the state.

    The serial and the distributed initializer share the function. The case's
    ``initial_conditions.density`` replaces the reference density. The case's
    ``initial_conditions.velocity`` is the total rms speed, authored in the case's own
    unit system. The turbulent Mach number ``sqrt(<u_i u_i>) / cs`` is frame-invariant,
    so when the case states an amplitude, ``cs = u_rms / Ma`` carries the frame across
    to the equation of state. A case that states none takes the lattice amplitude of
    the physics, for which the reference temperature of the lattice is the matching
    ``cs^2``.

    Args:
        solver: The LBM solver.
        ic: The ``initial_conditions`` block.

    Returns:
        The density, the total rms speed and ``cs^2`` of the equation of state.

    Raises:
        ValueError: If the case states no amplitude and the physics provides none.
    """
    ref = solver.physics.physics_parameters.reference.as_mapping()
    rho0 = ic.density if ic.density is not None else float(ref["density"])
    cs_squared = lattice_variance(solver.physics)
    turbulent_rms_velocity = ic.velocity
    amplitude_from_config = turbulent_rms_velocity is not None
    if turbulent_rms_velocity is None:
        turbulent_rms_velocity = freestream_speed(solver.physics)
    if isinstance(turbulent_rms_velocity, torch.Tensor):
        turbulent_rms_velocity = turbulent_rms_velocity.item()
    if turbulent_rms_velocity is None:
        raise ValueError(
            "Homogeneous isotropic turbulence initial_conditions: no amplitude "
            "given and the solver provides "
            "no velocity_init. Set initial_conditions.velocity or parameters.mach."
        )
    mach = solver.physics.physics_parameters.as_mapping().get("mach")
    if amplitude_from_config and mach:
        cs_squared = (float(turbulent_rms_velocity) / float(mach)) ** 2
    return rho0, turbulent_rms_velocity, cs_squared


@initializer("Re-50k_Ma-1en1", "Re-50k_Ma-1en1_3d", initial_conditions=HitIC)
def init_hit(solver: KineticSolver, ctx: InitializeContext, ic: HitIC) -> Fields:
    """
    Paint homogeneous isotropic turbulence for the isothermal LBM solver.

    The solver is weakly compressible. The function supports 2D and 3D. The number of
    axes of ``discretization.spatial.grid`` sets the dimension. When domain
    decomposition is enabled on *solver* with more than one rank, the function delegates
    to :mod:`initialize_distributed`, the mpi4py-fft path. The spectral work and the
    populations then stay rank-local.

    The Reynolds number does not enter the velocity synthesis. It reaches the initial
    state only through the viscosity ``nu`` in ``fneq_hit``. The physics sets ``nu`` in
    ``WeaklyCompressibleFluidsPhysicsParameters.resolve_kinematic_viscosity``. It uses
    ``L = N_x``, the number of cells along the first axis, and ``U = Ma cs``, which here
    is the total rms speed ``sqrt(<u_i u_i>)``. The Reynolds number is on the box, since
    the case states no ``reference.length``. A case that sets
    ``initial_conditions.velocity`` gets that initial amplitude ``U``, but ``nu`` still
    comes from ``Ma cs``. Unless ``U`` equals ``Ma`` times the sound speed in the case's
    own units, the flow runs at ``Re U / (Ma cs)`` and not at the stated Re.

    The initialization has four steps. They follow the HIT initialization report,
    Sections A to D::

        Step 1. Generate a divergence-free velocity field with a Passot-Pouquet
                energy spectrum ([@Passot1987]), by the Rogallo random-phase
                synthesis ([@Rogallo1981]).
        Step 2. Solve the incompressible pressure Poisson equation in Fourier space.
                The pressure fluctuation then fits the velocity field
                ([@Brachet1983]; report Sec. B).
        Step 3. Set the lattice density from the isothermal equation of state:
                rho = rho_0 + delta_p / cs^2 (report Sec. C).
        Step 4. (solver, through fneq_hit) Add the Skordos / Latt-Chopard
                non-equilibrium correction ([@Skordos1993]; [@Latt2006]) from the
                Chapman-Enskog expansion.
                It puts the populations on the kinetic slow manifold from t = 0
                (report Sec. D).

    The function checks the synthesized field with ``check_synthesized_state``: it is
    divergence free, has the target kinetic energy and zero mean, and is isotropic
    within 15 percent, and the density is positive. A state that fails a check raises
    ``ValueError``. The distributed path makes the same checks on the same limits.

    Args:
        solver: The LBM solver with the lattice, the parameters and the equilibria.
        ctx: The initialize context of the case.
        ic: The ``initial_conditions`` block, validated against ``HitIC``. Its
            ``velocity`` is the total rms speed and its ``density`` replaces the
            reference density.

    Returns:
        The painted observables. A multi-rank domain decomposition returns the
        ``InitializeResult`` of ``init_hit_distributed`` instead.
    """
    discretization = ctx.discretization

    grid_shape = tuple(discretization.spatial.require_grid())
    D = len(grid_shape)
    device = solver.numeric.device
    dtype = solver.numeric.dtype
    k0 = ic.k0
    seed = ic.random_seed
    rho0, turbulent_rms_velocity, cs_squared = _state_scales(solver, ic)

    # Only import the mpi4py-fft distributed module when it is actually needed
    # (multi-rank DD); the serial CPU path must not require mpi4py.
    if _hit_uses_distributed_ic(solver):
        dist_mod = _load_initialize_distributed()
        return dist_mod.init_hit_distributed(
            solver,
            ctx,
            k0=k0,
            seed=seed,
            reference_density=rho0,
            rms_velocity=turbulent_rms_velocity,
            cs_squared=cs_squared,
        )

    # =====================================================================
    #  Step 1: Synthesize divergence-free velocity field.
    # =====================================================================
    # The Passot-Pouquet spectrum is parameterized by the one-component RMS
    # velocity u' where K = (D/2) u'^2, so convert total RMS speed to u'.
    u_rms = turbulent_rms_velocity / math.sqrt(D)
    velocity = synthesize_velocity(grid_shape, u_rms, k0, device, dtype, seed)
    # velocity shape: (1, D, *grid_shape)

    # =====================================================================
    #  Step 2: Solve pressure Poisson equation
    #          (report Sec. B; [@Brachet1983])
    # =====================================================================
    delta_p = _pressure_poisson_solve(velocity, rho0, grid_shape, device, dtype)
    # delta_p shape: (1, 1, *grid_shape)

    # =====================================================================
    #  Step 3: Set density from isothermal equation of state
    #          (report Sec. C)
    #
    #  For the isothermal LBM: p = cs^2 * rho
    #  So: rho = rho_0 + delta_p / cs^2
    #
    #  The density fluctuation delta_rho / rho_0 = delta_p / (rho_0 cs^2)
    #  is O(Ma^2) — small but nonzero.  For Ma = 0.1, this is O(10^{-2}).
    #  Setting rho = rho_0 uniformly (skipping this step) triggers an
    #  acoustic transient of amplitude ~ rho_0 * u_rms^2 (report Sec. B.7,
    #  C; [@Yu2005]).
    # =====================================================================
    density = rho0 + delta_p / cs_squared
    # density shape: (1, 1, *grid_shape)

    # --- Diagnostics: the divergence, the energy, the mean, the isotropy, the density ---
    # The divergence is the largest mode of div(u) with the unnormalized DFT:
    # div_hat = sum_d [ i * dk_d * k_d * u_hat_d ].
    k_components, _ = _build_wavenumber_grid(grid_shape, device, dtype)
    dk = [2.0 * math.pi / n for n in grid_shape]
    fft_dims = list(range(D))
    div_hat = sum(
        1j * dk[d] * k_components[d] * torch.fft.fftn(velocity[0, d], dim=fft_dims)
        for d in range(D)
    )
    check_synthesized_state(
        max_divergence=torch.max(torch.abs(div_hat)).item(),
        kinetic_energy=0.5 * torch.sum(velocity[0] ** 2, dim=0).mean().item(),
        kinetic_target=(D / 2.0) * u_rms**2,
        mean_velocity=[velocity[0, d].mean().item() for d in range(D)],
        component_rms=[velocity[0, d].square().mean().sqrt().item() for d in range(D)],
        target_rms=u_rms,
        min_density=density.min().item(),
    )

    # Observable-only IC (docs/utils/normalization.qmd, "Initialization policy"): PHYSICAL
    # observables and nothing else. The solver converts them once and builds the
    # equilibrium; the Skordos non-equilibrium part comes from the
    # ``fneq_hit`` hook, called by the solver with LATTICE-frame
    # fields (the analytic seed replaces the consistent initialization).
    return paint_observables(
        solver,
        ctx,
        lambda *_: {
            "density": density[0, 0],
            "velocity": velocity[0].movedim(0, -1),
            "temperature": constant_temperature(solver.physics, density).item(),
        },
        mesoscopic={"stability_scale": 2.0},
    )


# The forced cases take the same state with no corrector, so the solver seeds them with
# the consistent initialization, on one rank and on several. This copy must stay above the
# corrector decorator, because ``for_cases`` copies the corrector it has at the moment it
# is called.
init_hit_forced = init_hit.for_cases(
    "Re-1k_Ma-1en1_linear_forced_3d", "Re-1k_Ma-1en1_random_modes_forced_3d"
)


@init_hit.population_corrector
def fneq_hit(
    solver: KineticSolver, observables: Mapping[str, torch.Tensor], ic: HitIC
) -> dict[str, torch.Tensor]:
    """
    Return the Skordos / Latt-Chopard correction for homogeneous isotropic turbulence.

    The solver calls it after normalization. The fields are then in the lattice frame,
    and the hook needs no unit conversion.

    Args:
        solver: The LBM solver.
        observables: The lattice-frame observables, with ``velocity`` of shape
            ``(1, D, *grid_shape)`` and ``density`` of shape ``(1, 1, *grid_shape)``.
        ic: The ``initial_conditions`` block. The correction does not read it.

    Returns:
        ``{"F": f_neq}``, with ``f_neq`` of shape ``(1, Q, *grid_shape)``.
    """
    if _hit_uses_distributed_ic(solver):
        return _load_initialize_distributed().fneq_hit_distributed(solver, observables)
    velocity = observables["velocity"]
    density = observables["density"]
    return {
        "F": non_equilibrium_from_strain(solver, density, strain_rate_tensor(velocity))
    }


class CompressibleHitIC(InitialConditions):
    """The spectrum's peak and the random phases of the velocity of a decaying gas."""

    # The peak wavenumber of the spectrum, an integer mode index.
    k0: int = 4
    # The seed of the random phases.
    random_seed: int = 42


@initializer(
    "compressible_decay_2d",
    "compressible_decay_3d",
    initial_conditions=CompressibleHitIC,
)
def init_compressible_hit(
    solver: KineticSolver, ctx: InitializeContext, ic: CompressibleHitIC
) -> Fields:
    """
    Paint the solenoidal start of a decaying compressible turbulence on the LBM.

    The state is the fourth initial condition of [@Samtaney2001, Sec. II.C]: a
    divergence-free velocity with the energy spectrum ``E(k) = A k^4 exp(-2 k^2/k0^2)``
    (Eq. 2.9) on a gas of uniform density, pressure and temperature. The paper finds
    that the initial thermodynamic fluctuations change the decay by less than 5 percent
    when the turbulent Mach number is below 0.5. The velocity is the random-phase
    synthesis of [@Rogallo1981], which has this spectrum. The total rms speed is the
    freestream speed of the physics, ``Ma sqrt(gamma R T)``, so ``parameters.mach`` is
    the turbulent Mach number ``sqrt(<u_i u_i>) / c`` of the paper.

    The populations are seeded on the equilibrium. The compressible physics has no
    analytic non-equilibrium seed (``docs/notes/plans/compressible_hit_tgv_initial_conditions.md``).

    Args:
        solver: The LBM solver of a compressible physics.
        ctx: The initialize context of the case.
        ic: The peak wavenumber and the seed of the random phases.

    Returns:
        The painted observables: uniform ``density`` and ``temperature``, and the velocity.

    Raises:
        NotImplementedError: If the run is domain-decomposed over more than one rank.
        ValueError: If the physics provides no freestream speed.
    """
    if _hit_uses_distributed_ic(solver):
        raise NotImplementedError(
            "the compressible HIT start is serial: use one rank or the "
            "weakly compressible HIT cases"
        )
    grid_shape = tuple(ctx.discretization.spatial.require_grid())
    rms_speed = freestream_speed(solver.physics)
    if rms_speed is None:
        raise ValueError(
            "compressible HIT: the physics provides no freestream speed. "
            "Set parameters.mach."
        )
    velocity = synthesize_velocity(
        grid_shape,
        float(rms_speed) / math.sqrt(len(grid_shape)),
        ic.k0,
        solver.numeric.device,
        solver.numeric.dtype,
        ic.random_seed,
    )
    return paint_observables(
        solver,
        ctx,
        lambda *_: {
            "density": reference_state(solver, ctx, "density"),
            "temperature": reference_state(solver, ctx, "temperature"),
            "velocity": velocity[0].movedim(0, -1),
        },
    )
