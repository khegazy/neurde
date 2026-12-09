# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The population model of a kinetic solver, for the finite-volume solver and the LBM.

The package holds moments, populations and their contracts, gauges and the equilibrium
helpers. The Grad and Hermite transforms and the Grad walls are in
:mod:`neurde.kinetic.polynomials.hermite`. The delivery that is specific to one solver
lives under that solver's package. It covers the LBM fluid-solid links and the finite-volume
ghost faces.

The floors that keep positivity and thermodynamic quantities use ``Numeric.floor``. The
guards against roundoff and division by zero use ``Numeric.eps``, or the ``floor`` of
the :class:`~neurde.lattice.lattice.Lattice`. A free kernel takes explicit ``floor`` and
scale arguments from the solver or the lattice. The constants of algorithm policy live
in ``neurde.constants``: CFL, tau min, ELBM and the face-PC reject scales.
"""
