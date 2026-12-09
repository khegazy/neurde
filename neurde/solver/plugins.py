# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Import the solver modules so that each ``@register_solver`` fills the registry.

The LBM, the finite-volume solver and surrogate solver modules populate ``SOLVER_REGISTRY`` when this file
imports them. The first call of :func:`neurde.solver.get_solver_class` loads this module
through ``ensure_package_plugins``. It is separate from ``registry.py`` so that
importing the registry does not import every solver. Only a caller that needs a solver
pays that cost.
"""

from neurde.solver.finite_volume import solver as _finite_volume_solver  # noqa: F401
from neurde.solver.lbm import solver as _lbm_solver  # noqa: F401
from neurde.solver.surrogate import solver as _surrogate_solver  # noqa: F401
