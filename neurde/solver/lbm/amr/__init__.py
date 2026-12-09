# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Block-structured adaptive mesh refinement of the lattice Boltzmann solver.

The package holds :class:`~neurde.solver.lbm.amr.hierarchy.LbmHierarchy`, which couples a
coarse level to a refined slab of it. The solver imports it from the module.
"""
