# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Import the built-in forcing laws so that their decorators register them.

``ensure_package_plugins("neurde.forcing")`` loads this module by the ``plugins.py``
convention of the repository. Nothing imports it by name.
"""

from neurde.forcing.laws import (  # noqa: F401
    constant,
    darcy_forchheimer,
    linear,
    multipole,
    random_modes,
    sum,
    uniform_energy,
)
