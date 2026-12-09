# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A homogenized porous medium: what a run adds to a physics to carry one.

A grid that does not resolve the grains of a medium sees each cell as a mix of fluid and
solid. The volume-averaged equations then have the porosity in the inertia, the pressure
force and the viscous stress, and a drag of the solid. Both solvers carry them in the pore
variables of a duct, the mass per bulk volume and the pore velocity
(:doc:`/lattice-boltzmann/homogenized-media`). The data of the medium is the
``porous_medium`` block of the case (``neurde.config``, ``neurde.grid`` and ``neurde.context``,
which the lower layers need). This package holds the rest:

- ``physics``: the porous variant of a physics, built by the solver when the case has a
  medium. A physics knows nothing of the medium.
- ``schemes``: the variant of each physics that has one.
- ``viscosity``: the viscous force of the medium on the finite-volume step.
- ``face_flux``: the flux of a face through the pores, on the finite-volume step.

A plugin adds the variant of its own physics with
:func:`~neurde.porous.physics.register_porous_physics`.
"""

# The variants of the built-in physics register as the package is imported, so a registry
# that a caller reads is full (neurde/config/plugins.py).
from neurde.porous import plugins as _plugins  # noqa: E402, F401
