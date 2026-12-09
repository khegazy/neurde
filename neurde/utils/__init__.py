# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Shared helpers that depend on no other Neurde package.

The package offers tensor, path, device, memory and numerical-kernel utilities, the
network blocks in ``ml`` and the parts of the Newton solves in ``newton``. It imports
nothing from another Neurde package, so a module of any layer can import it without a
cycle.
"""
