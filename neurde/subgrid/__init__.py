# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The subgrid closures, which add the viscosity of the scales a solver does not resolve.

The closures take the solver's units, so the lattice step and the finite-volume step apply the
same model. ``eddy`` is the subgrid part: the gradient closures (WALE, Vreman, sigma) and the
dynamic constant. ``sensors`` and ``shock`` are the unstable-scale part at a shock: the flow
sensors and the shock viscosity they switch on. ``effective`` is the part of the medium: the
ratio of the viscosity of a homogenized cell to the viscosity of the fluid.
"""

# The built-in entries register as the package is imported, so a registry that a
# caller reads is full (neurde/config/plugins.py).
from neurde.subgrid import plugins as _plugins  # noqa: E402, F401
