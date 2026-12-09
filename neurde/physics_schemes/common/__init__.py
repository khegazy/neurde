# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Parts a physics chooses: its capabilities and the code that several physics share.

The package holds the capability interfaces in
:mod:`~neurde.physics_schemes.common.capabilities`, which carry no code. It also holds a
constant-time relaxation, an isothermal physics and the multipole sources. The package imports :mod:`neurde.physics_schemes.base`. The base never imports
the package.
"""
