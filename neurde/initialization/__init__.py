# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Initial states that more than one case group paints.

A group's ``initialize.py`` registers its cases with
:func:`neurde.initialization.hooks.initializer`. It calls the painters here when the
state is a problem the library knows, such as a Riemann problem or a double shear layer.
A state that only one group has stays in that group.
"""
