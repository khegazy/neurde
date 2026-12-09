# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial state of the isentropic vortex cases: the vortex of Shu in a uniform flow.

The case states the vortex in its ``initial_conditions``. The loader reads the
initializers of the ``isentropic_vortex`` cases from this file. It registers the shared
:func:`~neurde.initialization.vortex.paint_vortex` for the cases ``default``, ``fast``
and ``finite_volume_3d``.
"""

from neurde.api.initialization import IsentropicVortexIC, initializer, paint_vortex

vortex = initializer(
    "default", "fast", "finite_volume_3d", initial_conditions=IsentropicVortexIC
)(paint_vortex)
