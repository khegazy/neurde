# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The Grad and Hermite machinery that both kinetic solvers use.

``basis`` holds the Hermite basis on a product lattice: the exponents, the moments, the
coefficient cascade and the reconstruction. ``grad`` maps populations between frames
by a regularized Grad projection built on ``basis``. The frame map and the
semi-Lagrangian read use it. ``wall`` reconstructs the ghost populations of a wall for
the ghost cells of the finite-volume solver. It contracts them toward the wall
equilibrium where they would go negative. ``kernels``
holds the compiled kernels that both dispatch to.

What is specific to one solver lives in the package of that solver: the frame map, the
lattice kinetics and the delivery of a ghost population.
"""
