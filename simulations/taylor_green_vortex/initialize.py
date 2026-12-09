# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Paint the initial state of the Taylor-Green vortex cases.

One initializer, ``init_tgv``, serves every case in this group. A case's Reynolds and
Mach numbers reach it through the physics, not through its case id. The state is the
analytic velocity, the analytic pressure perturbation and the density of the isothermal
equation of state. ``fneq_tgv`` adds the analytic non-equilibrium correction.

The loader imports this file for the group ``taylor_green_vortex``. It is a separate
file because every group registers its own initializers in
``simulations/<group>/initialize.py``.
"""

import math
from collections.abc import Mapping

import torch
from neurde.api.core import Fields
from neurde.api.initialization import (
    InitialConditions,
    InitializeContext,
    initializer,
    non_equilibrium_from_strain,
    paint_observables,
    reference_state,
)
from neurde.api.physics import constant_temperature, lattice_variance
from neurde.api.solvers import KineticSolver

# ---------------------------------------------------------------------------
#  Coordinate grid
# ---------------------------------------------------------------------------


def _build_coordinate_grid(
    grid_shape: tuple[int, ...], device: torch.device, dtype: torch.dtype
) -> list[torch.Tensor]:
    """
    Return the cell centres of the periodic box ``[0, 2π)^D``.

    The box is the case's box. Cell ``i`` of ``N`` has its centre at
    ``(i + 1/2) 2π / N``, a fraction ``(i + 1/2) / N`` of the way across. The vortex is
    therefore the same field of the box for any cell count and any length unit of the
    case.

    The point ``x = 2π`` is the point ``x = 0`` and is not a separate grid point.
    ``torch.linspace(0, 2π, N)`` would include both, give intervals of ``2π / (N - 1)``
    and break the periodicity. That was the latent bug of the old code in
    ``simulations/taylor_green_vortex/old/3d_q27/modules/initialize.py:41-43``, which is
    no longer in the tree.

    Args:
        grid_shape: The number of cells along each axis.
        device: The device of the result.
        dtype: The floating-point type of the result.

    Returns:
        The D coordinate tensors, each shaped like ``grid_shape``, from
        ``torch.meshgrid(..., indexing="ij")``.
    """
    axes = [
        (torch.arange(N, device=device, dtype=dtype) + 0.5) * (2.0 * math.pi / N)
        for N in grid_shape
    ]
    coords = torch.meshgrid(*axes, indexing="ij")
    return list(coords)


# ---------------------------------------------------------------------------
#  Analytic velocity field
# ---------------------------------------------------------------------------


def _velocity_analytic(coords: list[torch.Tensor], U0: float, k: int) -> torch.Tensor:
    """
    Return the analytic Taylor-Green vortex velocity at t = 0.

    The 2D field is the Taylor vortex [@Taylor1923] (TGV report Sec. A.1)::

        u =  U0 * sin(k*x) * cos(k*y)
        v = -U0 * cos(k*x) * sin(k*y)

    The 3D field is the Brachet vortex [@Brachet1983, Eq. 1] (TGV report Sec. B.1)::

        u =  U0 * sin(x) * cos(y) * cos(z)
        v = -U0 * cos(x) * sin(y) * cos(z)
        w =  0

    The component ``w`` is exactly zero (report Sec. E.2.6).

    Args:
        coords: The D coordinate tensors, each of shape ``grid_shape``.
        U0: The velocity amplitude.
        k: The integer wavenumber. Only the 2D form uses it. The 3D Brachet form has
            ``k = 1``.

    Returns:
        The velocity, shape ``(D, *grid_shape)``.

    Raises:
        ValueError: If the number of axes is not 2 or 3.
    """
    D = len(coords)
    if D == 2:
        x, y = coords
        u = U0 * torch.sin(k * x) * torch.cos(k * y)
        v = -U0 * torch.cos(k * x) * torch.sin(k * y)
        return torch.stack([u, v], dim=0)
    elif D == 3:
        x, y, z = coords
        u = U0 * torch.sin(x) * torch.cos(y) * torch.cos(z)
        v = -U0 * torch.cos(x) * torch.sin(y) * torch.cos(z)
        w = torch.zeros_like(u)  # exact zero, no roundoff
        return torch.stack([u, v, w], dim=0)
    else:
        raise ValueError(f"Unsupported spatial dimension D={D}; expected 2 or 3.")


# ---------------------------------------------------------------------------
#  Analytic pressure perturbation
# ---------------------------------------------------------------------------


def _pressure_perturbation_analytic(
    coords: list[torch.Tensor], U0: float, rho0: float, k: int
) -> torch.Tensor:
    """
    Return the analytic pressure perturbation ``delta_p`` at t = 0.

    The 2D field is the Taylor one (TGV report Sec. A.2; Wikipedia; [@Lethe]; Saad 2019)::

        delta_p = +(rho0 * U0^2 / 4) * (cos(2*k*x) + cos(2*k*y))

    The 3D field is the Brachet one [@Brachet1983, Eq. 1] (TGV report Sec. B.1 and B.2)::

        delta_p = +(rho0 * U0^2 / 16) * (cos(2x) + cos(2y)) * (cos(2z) + 2)

    The prefactors +1/4 (2D) and +1/16 (3D) are positive. The perturbation is positive
    at the origin and negative at ``(pi/2, pi/2[, 0])``. Earlier drafts of the TGV
    report had a -1/4 sign. The corrected form matches Wikipedia, [@Lethe], Saad 2019 and
    [@MindSporeFlow]. TGV report Sec. J.3 has the full derivation.

    Args:
        coords: The D coordinate tensors, each of shape ``grid_shape``.
        U0: The velocity amplitude.
        rho0: The reference density.
        k: The wavenumber. Only the 2D form uses it.

    Returns:
        The pressure perturbation, shape ``grid_shape``.

    Raises:
        ValueError: If the number of axes is not 2 or 3.
    """
    D = len(coords)
    if D == 2:
        x, y = coords
        return (rho0 * U0**2 / 4.0) * (torch.cos(2 * k * x) + torch.cos(2 * k * y))
    elif D == 3:
        x, y, z = coords
        return (
            (rho0 * U0**2 / 16.0)
            * (torch.cos(2 * x) + torch.cos(2 * y))
            * (torch.cos(2 * z) + 2.0)
        )
    else:
        raise ValueError(f"Unsupported spatial dimension D={D}; expected 2 or 3.")


# ---------------------------------------------------------------------------
#  Analytic strain-rate tensor
# ---------------------------------------------------------------------------


def _strain_rate_analytic(
    coords: list[torch.Tensor], U0: float, k: int
) -> torch.Tensor:
    """
    Return the analytic strain-rate tensor ``S_ab = 0.5 (d_a u_b + d_b u_a)`` at t = 0.

    The derivatives are taken in the ``[0, 2π)`` coordinate of *coords*. A caller in
    lattice units multiplies the result by ``2π / N`` (see ``fneq_tgv``). The function
    uses the closed-form gradients, with no FFT and no finite differences. TGV report
    Sec. J.4 directs the code to use them. A population-moment check then tests the
    Hermite projection and not the differencing scheme.

    The 2D Taylor form is (TGV report Sec. C.1 step 5-6)::

        S_xx = +U0 k cos(kx) cos(ky)
        S_yy = -U0 k cos(kx) cos(ky)  =  -S_xx
        S_xy = 0  (exact, so Pi^neq_xy === 0; report Sec. H point 3)

    The 3D Brachet form, with ``k = 1`` by definition, is (TGV report Sec. D.2 and
    D.3)::

        S_xx = +U0 cos(x) cos(y) cos(z)
        S_yy = -U0 cos(x) cos(y) cos(z)  =  -S_xx
        S_zz = 0
        S_xy = 0  (so Pi^neq_xy === 0)
        S_xz = -0.5 * U0 sin(x) cos(y) sin(z)   (vortex-stretching component)
        S_yz = +0.5 * U0 cos(x) sin(y) sin(z)   (vortex-stretching component)

    The trace ``S_kk`` is zero by construction, because the flow is incompressible. The
    function asserts it as a cheap check for typos.

    Args:
        coords: The D coordinate tensors, each of shape ``grid_shape``.
        U0: The velocity amplitude.
        k: The integer wavenumber. Only the 2D form uses it. The 3D form has ``k = 1``.

    Returns:
        The symmetric tensor with zero trace, shape ``(D, D, *grid_shape)``.

    Raises:
        ValueError: If the number of axes is not 2 or 3.
    """
    D = len(coords)
    if D == 2:
        x, y = coords
        Sxx = U0 * k * torch.cos(k * x) * torch.cos(k * y)
        Syy = -Sxx
        Sxy = torch.zeros_like(Sxx)
        S = torch.zeros(2, 2, *Sxx.shape, device=Sxx.device, dtype=Sxx.dtype)
        S[0, 0] = Sxx
        S[1, 1] = Syy
        S[0, 1] = Sxy
        S[1, 0] = Sxy
    elif D == 3:
        x, y, z = coords
        diag = U0 * torch.cos(x) * torch.cos(y) * torch.cos(z)
        Sxz = -0.5 * U0 * torch.sin(x) * torch.cos(y) * torch.sin(z)
        Syz = +0.5 * U0 * torch.cos(x) * torch.sin(y) * torch.sin(z)
        S = torch.zeros(3, 3, *diag.shape, device=diag.device, dtype=diag.dtype)
        S[0, 0] = diag
        S[1, 1] = -diag
        # S_zz = 0; S_xy = 0  (left as zero from torch.zeros above)
        S[0, 2] = Sxz
        S[2, 0] = Sxz
        S[1, 2] = Syz
        S[2, 1] = Syz
    else:
        raise ValueError(f"Unsupported spatial dimension D={D}; expected 2 or 3.")

    # Trace check (incompressibility).  Should be exactly zero by construction.
    trace = torch.stack([S[i, i] for i in range(D)]).sum(dim=0)
    max_trace = torch.max(torch.abs(trace)).item()
    assert max_trace < 1e-13, (
        f"Strain-rate trace not zero: max|S_kk| = {max_trace:.2e}. "
        "This indicates a typo in _strain_rate_analytic."
    )
    return S


# ---------------------------------------------------------------------------
#  Main entry point
# ---------------------------------------------------------------------------


class TaylorGreenIC(InitialConditions):
    """The vortex's wavenumber, which the non-equilibrium seed reads too."""

    # The wavenumber of the vortex. Only the 2D form uses it. The 3D Brachet form is
    # ``k = 1`` by definition [@Brachet1983, Eq. 1], and a 3D case that
    # states another is an error.
    k: int = 1


@initializer(
    "Re-50k_Ma-1en1",
    "Re-50k_Ma-1en1_debug_128",
    "Re-1600_Ma-1en1_3d",
    initial_conditions=TaylorGreenIC,
)
def init_tgv(
    solver: KineticSolver, ctx: InitializeContext, ic: TaylorGreenIC
) -> Fields:
    """
    Paint the Taylor-Green vortex, in the 2D Taylor form or the 3D Brachet form.

    The solver is the weakly compressible isothermal LBM solver. The number of axes of
    ``discretization.spatial.grid`` sets the dimension. The pipeline is in TGV report
    Sections C.1 and D.1. This function does steps 1 to 3 and returns the macroscopic
    state. The solver does the rest::

        Step 1.  Analytic velocity field on a periodic [0, 2*pi)^D grid.
        Step 2.  Analytic pressure perturbation, with no Poisson solve.
        Step 3.  Density from the isothermal EOS: rho = rho0 + delta_p / cs^2.
        Step 4a. (solver) Equilibrium populations Feq, built after the conversion.
        Step 4b. (solver, through fneq_tgv) Correction f_neq from the analytic
                 strain rate, with the corrected Skordos / Latt-Chopard projection
                 (TGV report Sec. C.1 step 7; [@Krueger2017, Eq. 5.86]).
        Step 5.  (solver) F = Feq + f_neq.

    The amplitude ``U0`` is ``M_max * cs``, with no division by ``sqrt(D)`` (TGV report
    Sec. F.0 and J.1). Every published Taylor-Green vortex benchmark uses this
    convention [@Brachet1983; @DeBonis2013; @Geier2021]. Homogeneous isotropic
    turbulence differs. It uses ``Ma_t = sqrt(2K) / cs``.

    The Reynolds number does not enter the velocity, the pressure or the density. It
    reaches the initial state only through the viscosity ``nu`` in ``fneq_tgv``. The
    physics sets ``nu`` in
    ``WeaklyCompressibleFluidsPhysicsParameters.resolve_kinematic_viscosity``. It uses
    ``U = Ma cs``, which here is the peak amplitude ``U0``, and ``L = N_x``, the number
    of cells along the first axis. That length is the whole box and not the benchmark's
    ``N / (2π)``. The Re-1600 case therefore states ``reynolds`` as ``1600 * 2π``, which is
    Re 1600 in the benchmark's terms. A case that sets
    ``initial_conditions.velocity`` gets that initial amplitude ``U``, but ``nu`` still
    comes from ``Ma cs``. Unless ``U`` equals ``Ma`` times the sound speed in the case's
    own units, the flow runs at ``Re U / (Ma cs)`` and not at the stated Re.

    Assertions check the painted state: the realized maximum Mach number, a zero ``w``
    component in 3D and a positive density.

    Args:
        solver: The LBM solver with the lattice and the parameters.
        ctx: The initialize context of the case.
        ic: The ``initial_conditions`` block, validated against ``TaylorGreenIC``. Its
            ``velocity`` replaces the amplitude ``U0`` and its ``density`` replaces the
            reference density.

    Returns:
        The painted observables: physical observables only.

    Raises:
        ValueError: If the cells per axis differ, if a 3D case sets ``k`` other than 1,
            or if no amplitude is available.
    """
    discretization = ctx.discretization
    grid_shape = tuple(discretization.spatial.require_grid())
    D = len(grid_shape)
    # The field spans [0, 2 pi) on every axis. With unequal cell counts its lattice-unit
    # divergence is nonzero and the non-equilibrium seed's d/dx differs per axis.
    if len(set(grid_shape)) != 1:
        raise ValueError(
            "The Taylor-Green vortex needs the same number of cells along every axis; "
            f"got {grid_shape}."
        )
    device = solver.numeric.device
    dtype = solver.numeric.dtype

    # =====================================================================
    #  Parameter extraction
    # =====================================================================
    # Prefer the stated density; the physics' reference otherwise.
    rho0 = reference_state(solver, ctx, "density", stated=ic.density, default=1.0)

    # Wavenumber.  Only used in 2D; 3D Brachet form is k=1 by canonical
    # definition [@Brachet1983, Eq. 1].  Reject k != 1 in 3D to avoid
    # silent disagreement with published reference data.
    k = ic.k
    if D == 3 and k != 1:
        raise ValueError(
            "The 3D Taylor-Green vortex uses the canonical Brachet (1983) form "
            f"with k=1; got k={k}. "
            "Set k=1 (or omit it) in the case config."
        )

    # cs^2 = the lattice variance theta_0, in the case's units.
    cs_squared = lattice_variance(solver.physics)

    # U0 amplitude.
    #
    # Convention (TGV report Sec. F.0, J.1): U0 = M_max * cs, the maximum
    # local Mach number times the lattice sound speed.  This is the universal
    # Taylor-Green vortex convention [@Brachet1983; @DeBonis2013; @Geier2021]
    # and differs from homogeneous isotropic turbulence, which uses
    # turbulent Ma_t = sqrt(2K)/cs and divides by sqrt(D).  Do NOT introduce a
    # sqrt(D) division here -- doing so would silently disagree with every
    # published Taylor-Green vortex benchmark by sqrt(2) in 2D and 2 in 3D.
    #
    # The amplitude is authored in the config's own unit system. Precedence:
    # explicit ``initial_conditions.velocity`` -> velocity_init -> mach. When the amplitude
    # comes from config and mach is set, cs^2 = (U0/Ma)^2 so the isothermal EOS
    # stays frame-consistent without touching scale factors.
    U0 = ic.velocity
    amplitude_from_config = U0 is not None
    if U0 is None:
        try:
            from neurde.api.physics import freestream_speed

            U0 = freestream_speed(solver.physics)
        except KeyError:
            U0 = solver.physics.physics_parameters.as_mapping().get("mach")
    if isinstance(U0, torch.Tensor):
        U0 = U0.item()
    if U0 is None:
        raise ValueError(
            "Taylor-Green vortex initial_conditions: no amplitude given and the "
            "solver provides "
            "neither reference.velocity nor mach.  Set initial_conditions.velocity "
            "or parameters.mach in the case config."
        )
    U0 = float(U0)

    mach = solver.physics.physics_parameters.as_mapping().get("mach")
    if amplitude_from_config and mach:
        cs_squared = (U0 / float(mach)) ** 2

    def observables(*_: torch.Tensor) -> dict[str, torch.Tensor | float]:
        # =================================================================
        #  Step 1: Coordinate grid, and the analytic velocity field
        # =================================================================
        coords = _build_coordinate_grid(grid_shape, device, dtype)
        velocity = _velocity_analytic(coords, U0, k)  # (D, *grid_shape)

        # Diagnostic: max|u|/cs == M_max (TGV report Sec. J.2), up to the peak falling
        # between cell centres: it is at most half a cell from one along each axis, where
        # the speed is short of U0 by (k pi / N)^2 / 2 of it, so a scaling by sqrt(D) is
        # far outside.
        max_u = torch.sqrt((velocity**2).sum(dim=0).max()).item()
        ma_realized = max_u / math.sqrt(cs_squared)
        ma_target = abs(U0) / math.sqrt(cs_squared)
        if ma_target > 0:
            rel = abs(ma_realized - ma_target) / ma_target
            wavenumber = k if D == 2 else 1
            sampling = D * (math.pi * wavenumber / min(grid_shape)) ** 2 / 2.0
            assert rel <= sampling, (
                f"Taylor-Green vortex max-Mach mismatch: realized {ma_realized:.6e}, "
                f"target {ma_target:.6e}, relative error {rel:.2e}. Did you "
                "accidentally divide U0 by sqrt(D) (homogeneous isotropic turbulence "
                "convention)?"
            )

        # 3D w-component must be exactly zero (TGV report Sec. E.2.6).
        if D == 3:
            max_w = torch.max(torch.abs(velocity[2])).item()
            assert max_w == 0.0, (
                "3D Taylor-Green vortex: w-component is not exactly zero, "
                f"max|w| = {max_w:.2e}. "
                "Use torch.zeros_like, not arithmetic that produces roundoff."
            )

        # =================================================================
        #  Step 2: Pressure perturbation and density (analytic, no Poisson solve)
        # =================================================================
        delta_p = _pressure_perturbation_analytic(coords, U0, rho0, k)

        # Density via isothermal EOS p = cs^2 rho (TGV report Sec. C step 4 /
        # Sec. H point 1).  The O(Ma^2) variation is consistent with the LBM
        # compressibility error itself [@Lallemand2000]; setting rho uniform would emit a spurious acoustic
        # transient [@MeiLuoLallemandDHumieres2006].
        density = rho0 + delta_p / cs_squared

        # Acoustic stability: density must be positive everywhere.
        min_density = density.min().item()
        assert min_density > 0, (
            f"Negative density detected: min(rho) = {min_density:.6e}. "
            "Mach number may be too high for the isothermal EOS."
        )
        return {
            "density": density,
            "velocity": velocity.movedim(0, -1),
            "temperature": constant_temperature(
                solver.physics, density[None, None]
            ).item(),
        }

    # Observable-only IC (docs/utils/normalization.qmd, "Initialization policy"): PHYSICAL
    # observables and nothing else. The solver converts them once and builds the
    # equilibrium; the analytic Skordos non-equilibrium part is supplied by the
    # ``fneq_tgv`` hook below, which the solver calls with
    # LATTICE-frame fields (the analytic seed replaces the consistent initialization).
    return paint_observables(
        solver, ctx, observables, mesoscopic={"stability_scale": 2.0}
    )


@init_tgv.population_corrector
def fneq_tgv(
    solver: KineticSolver, observables: Mapping[str, torch.Tensor], ic: TaylorGreenIC
) -> dict[str, torch.Tensor]:
    """
    Return the analytic Skordos / Latt-Chopard non-equilibrium correction of the vortex.

    The solver calls it after normalization. The observables are then in the lattice
    frame, and the hook needs no unit conversion. The lattice amplitude of the velocity
    comes from a projection of the field on the unit shape of the vortex, because the
    sampled maximum falls short of the peak between cell centres. The strain rate is the
    analytic one, scaled by ``2π / N`` from the ``[0, 2π)`` coordinate to lattice units.
    ``init_tgv`` refuses a grid that is not cubic, so ``N`` is the same on every axis.

    Args:
        solver: The LBM solver.
        observables: The lattice-frame observables, with ``velocity`` of shape
            ``(N, D, *grid_shape)`` and ``density`` of shape ``(N, 1, *grid_shape)``.
        ic: The ``initial_conditions`` block, whose wavenumber ``k`` the correction
            reads.

    Returns:
        ``{"F": f_neq}``, with ``f_neq`` of shape ``(N, Q, *grid_shape)``.
    """
    velocity = observables["velocity"]
    density = observables["density"]
    D = velocity.shape[1]
    grid_shape = tuple(velocity.shape[2:])
    N_simulations = velocity.shape[0]

    coords = _build_coordinate_grid(grid_shape, velocity.device, velocity.dtype)
    k = ic.k
    # Lattice velocity amplitude, read off the (already converted) field by projecting it
    # on the vortex's unit shape (the sampled maximum falls short of it, the peak being
    # between cell centres).
    shape = _velocity_analytic(coords, 1.0, k)
    U0_lattice = ((velocity[0] * shape).sum() / (shape * shape).sum()).item()

    # The analytic gradients are taken in the [0, 2 pi) coordinate theta, but the
    # lattice-frame field varies over N cells of unit spacing, so d/dx = (2 pi / N)
    # d/d(theta). init_tgv refuses a non-cubic grid, so N is the same on every axis.
    S_no_batch = _strain_rate_analytic(coords, U0_lattice, k) * (
        2.0 * math.pi / grid_shape[0]
    )
    f_neq = non_equilibrium_from_strain(solver, density, S_no_batch)
    if N_simulations > 1:
        f_neq = f_neq.expand(N_simulations, -1, *([-1] * D)).clone()
    return {"F": f_neq}
