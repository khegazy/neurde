# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The three quantities of a BGK step and the functions that take one to the next.

Every physics and both solvers read this one module, so they share one relation between
the viscous time, the time scale and the relaxation rate. What differs by physics is the
viscous time and the lattice that owns ``theta``. It is not a second formula.

* The **viscous time** ``t = nu / theta`` [@Qian1992; @ChenDoolen1998; @Latt2008, Sec. 2.4;
  @Krueger2017, Ch. 4] is what a physics states of how a population dissipates. It
  is in the time units of the run and is the same on every solver. The Henon shift
  [@Henon1987] gives a magnetic population the same relation over its own sub-lattice.
* The **time scale** ``tau = t + dt / 2`` (:func:`time_scale_of`) is the time that the
  collision relaxes by. The lattice stores it as ``time_scale``. The half step is the
  second-order discrete-time correction of the collision. The lattice step is one unit
  of time, so ``tau = 1/2 + nu / theta``. A finite-volume step takes it at its own
  ``dt``. :func:`viscous_time_of` is its inverse.
* The **relaxation rate** ``omega = dt / tau`` (:func:`relaxation_rate` and
  :func:`step_rate`) is the share of the distance to equilibrium that one step covers.

A weakly compressible, shallow-water or MHD fluid takes its kinematic viscosity over the
``theta`` of the fluid lattice. A magnetic population takes its resistivity over the
``theta`` of the magnetic sub-lattice. The compressible two-population physics takes its
dynamic viscosity over the per-cell pressure ``rho R T``, and it takes a Prandtl-linked
time for the energy. Those live with the physics
(``neurde/physics_schemes/compressible_fluids``). Callers pass the reference temperature
of the *owning* lattice and never a hardcoded ``1/3``.

``time_scale_of``, ``viscous_time_of``, ``relaxation_rate`` and ``source_share`` accept
Python floats or ``torch`` tensors, because plain arithmetic broadcasts over both.
``step_rate`` and ``floor_viscous_time`` take tensors.
"""

from __future__ import annotations

import torch


def time_scale_of[T: (float, torch.Tensor)](viscous_time: T, dt: T | float = 1.0) -> T:
    """
    Compute the time scale of a trapezoid-rule BGK step of length *dt*.

    The time scale is ``tau = t + dt / 2`` for a viscous time ``t``. The lattice step is
    one unit of time long, so its ``tau = 1/2 + t``. A finite-volume step takes it at
    its own ``dt``. The two solvers state ``t`` alike
    (:meth:`~neurde.physics_schemes.base.physics.BasePhysics.viscous_times`). For a
    transport coefficient ``nu`` over the temperature ``theta`` of its lattice, it is
    ``time_scale_of(nu / theta)`` [@Krueger2017, Eq. 4.17].

    Args:
        viscous_time: The viscous time ``t``, in the unit of ``dt``.
        dt: Length of the step. Default 1, the lattice step.

    Returns:
        The time scale ``tau``, in the unit of ``dt``.
    """
    return viscous_time + 0.5 * dt


def viscous_time_of[T: (float, torch.Tensor)](time_scale: T, dt: T | float = 1.0) -> T:
    """
    Compute the viscous time of a time scale, ``t = tau - dt / 2``.

    It is what a lattice collision applied (``tau = 1/2 + t`` at ``dt = 1``), in the
    quantity that the physics states and that the finite-volume step applies directly. A
    run records it (:func:`neurde.fields.variables.names.viscous_time_variable`). Times
    the temperature of its lattice, it is the transport coefficient:
    ``nu = (tau - 1/2) theta``.

    Args:
        time_scale: The time scale ``tau``, in the unit of ``dt``.
        dt: Length of the step. Default 1, the lattice step.

    Returns:
        The viscous time ``t``, in the unit of ``dt``.
    """
    return time_scale - 0.5 * dt


def relaxation_rate[T: (float, torch.Tensor)](time_scale: T) -> T:
    """
    Compute the share of the distance to equilibrium that one lattice step covers.

    The rate is ``omega = 1 / tau`` with ``tau`` the time scale, so
    ``f' = (1 - omega) f + omega f_eq``. A finite-volume step has its own ``dt``. It
    takes the rate from the viscous time with :func:`step_rate`, which equals this
    function at ``dt = 1``.

    Args:
        time_scale: The time scale ``tau``, in lattice units.

    Returns:
        The relaxation rate ``omega``.
    """
    return 1.0 / time_scale


def step_rate(
    viscous_time: torch.Tensor, dt: float | torch.Tensor = 1.0
) -> torch.Tensor:
    """
    Compute the relaxation rate of a step of length *dt* from the viscous time.

    The rate is ``omega = dt / (t + dt / 2)`` for the viscous time ``t``. It is the
    trapezoid ``b = 2 dt / (2 t + dt)``. Every BGK step reads this of the time of a
    physics, at its own ``dt``. The collide, bar-plus, face recovery and source
    coefficients of the finite-volume step are all functions of it
    (:mod:`neurde.solver.finite_volume.collision.relaxation`). At ``dt = 1`` it is the
    :func:`relaxation_rate` of the :func:`time_scale_of` it.

    Args:
        viscous_time: The viscous time ``t``, in the unit of ``dt``.
        dt: Length of the step. Default 1, the lattice step.

    Returns:
        The relaxation rate ``omega``.
    """
    return dt / time_scale_of(viscous_time, dt)


def floor_viscous_time(
    viscous_time: torch.Tensor, eps: float, dt: float | torch.Tensor = 1.0
) -> torch.Tensor:
    """
    Floor the viscous time at its validity bound, ``max(t, eps dt)``.

    *eps* is the roundoff of the working precision
    (:attr:`~neurde.context.numeric.Numeric.eps`). A BGK step of length *dt* multiplies
    the departure from equilibrium by ``1 - omega = (t - dt / 2) / (t + dt / 2)``
    (:func:`step_rate`). The modulus of that factor is at most one exactly when
    ``omega <= 2``, that is ``t >= 0``, a non-negative viscosity. At ``t = 0`` the
    factor is ``-1``. It is finite there. The non-hydrodynamic modes flip sign and
    nothing damps them. Below ``t = 0`` the factor passes ``-1`` and the modes grow. So
    ``t >= 0`` is where the collision is defined at all. It bounds the *validity* of the
    viscosity. It is not a criterion for stability, and a floor does not stabilise a
    marginal inviscid run. Every coefficient of the finite-volume step is written in
    ``omega`` and stays finite at ``t = 0``. On the lattice (``dt = 1``) the bound is
    ``tau >= 1/2`` [@Krueger2017, Ch. 4]. The finite-volume step reads the same relation
    at its own adaptive ``dt`` (``tau_c = t + dt / 2``).

    The floor is one unit of roundoff of the step. Then ``t + dt / 2`` is above
    ``dt / 2`` in floating point, and ``omega < 2`` holds in the arithmetic of the step
    (``tau >= 1/2 + eps`` on the lattice). The floor is relative to *dt*, so it does not
    depend on the grid or the units. A time above the floor is returned unchanged.

    The collision applies the floor where it reads a viscous time to collide
    (:meth:`neurde.solver.lbm.collide_step.CollideStep.time_scale`
    and :meth:`~neurde.solver.finite_volume.collision.collision.FiniteVolumeCollision.viscous_time`). A
    physics never applies it, so no physics can skip it. The compose step refuses an
    authored viscosity at or below zero. What reaches the floor is a driven or derived
    viscosity, such as a control track or ``nu = U L / Re`` with ``Re`` large. The
    startup report and the drive say so.

    Args:
        viscous_time: The viscous time ``t``, in the unit of ``dt``.
        eps: Roundoff of the working precision, dimensionless.
        dt: Length of the step. Default 1, the lattice step.

    Returns:
        The viscous time, with every value below ``eps * dt`` raised to it.
    """
    return torch.clamp(viscous_time, min=eps * dt)


def source_share[T: (float, torch.Tensor)](viscous_time: T, dt: T | float = 1.0) -> T:
    """
    Compute the share of a source that one BGK step delivers, ``1 - omega / 2``.

    The share is ``t / (t + dt / 2)``. At ``dt = 1`` it is the Guo prefactor
    ``1 - 1 / (2 tau)`` of the lattice. The finite-volume collide takes ``dt`` times the
    share of a source, and its bar-plus takes three quarters of that. The stress of the
    non-equilibrium populations is the transformed departure times the share. The
    function writes the share from ``t``, so it stays accurate when ``t << dt``.

    Args:
        viscous_time: The viscous time ``t``, in the unit of ``dt``.
        dt: Length of the step. Default 1, the lattice step.

    Returns:
        The share, dimensionless.
    """
    return viscous_time / time_scale_of(viscous_time, dt)
