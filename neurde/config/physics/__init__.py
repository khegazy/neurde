# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the config of each physics, one module for each physics.

The modules are acoustic, compressible_fluids, compressible_mhd, mhd, shallow_water and
weakly_compressible_isothermal_fluids. ``base`` holds the shared shapes and the
``PHYSICS_CONFIGS`` registry, and each module registers its config there.
"""
