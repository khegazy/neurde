# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The frozen description of a run: what is fixed before the first step.

`NeurdeContext` (``neurde.context.context``) holds the grid, the time axis, the units, the
physics and the numeric policy. `build_context` and `lattice_context`
(``neurde.context.build``) make it. The package does not import that file, which sits
above the physics registry. `Identity` (``neurde.context.identity``) names the
run's data on disk. `Numeric` (``neurde.context.numeric``) holds the device and the
precision. This package re-exports these three classes. A caller imports the other
modules by path: ``assets`` (the cache of external files), ``dimension`` (the physics dimension of a
case), ``porous_medium`` (the reader of the porosity),
``precision`` (the dtypes of a learned component), ``reload`` (what a dataset recorded)
and ``units_resolution`` (the `units:` key of a case).
"""

from __future__ import annotations

from neurde.context.context import NeurdeContext
from neurde.context.identity import Identity
from neurde.context.numeric import Numeric

__all__ = [
    "Identity",
    "NeurdeContext",
    "Numeric",
]
