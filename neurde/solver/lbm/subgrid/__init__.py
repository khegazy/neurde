# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The subgrid closures of the lattice step, held by the solver as ``solver.subgrid``.

A closure raises the relaxation time of a population beyond the physics' own.
``solver.subgrid`` is a :class:`~neurde.solver.lbm.subgrid.closures.SubgridClosures`.
``eddy`` closes the filtered equations for the eddies the grid does not resolve.
``effective_viscosity`` closes the volume-averaged equations of a homogenized medium.
``shock`` is the viscosity a flow sensor adds at a shock. They close different
averages, but the solver treats them alike
(:class:`~neurde.solver.lbm.subgrid.time_scale_closure.TimeScaleClosure`). What they compute
that the finite-volume step computes too is in :mod:`neurde.subgrid`.
"""
