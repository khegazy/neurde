# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The import of every shock-viscosity sensor, so each decorator registers its class.

The ``__init__.py`` of the package imports this module, so the registry is full once
any module of the package is imported. It is a separate file because the sensors import
the registry.
"""

from neurde.subgrid import shock as _shock  # noqa: F401
