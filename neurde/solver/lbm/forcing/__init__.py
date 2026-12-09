# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The discrete Guo and continuum-IBM source kernels of the lattice step.

The package builds the mechanical ``forcing_term`` of an LBM solver, evaluates the Guo and
multipole kernels, and puts sources into the populations. It exports
``guo_population_projection``.
"""

from __future__ import annotations

from .guo import guo_population_projection

__all__ = ["guo_population_projection"]
