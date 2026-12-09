# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The learned surrogate solver family.

Its solvers replace the physical step with a full-step ML model. A surrogate advances by
one network evaluation. The package holds the solver base
(:mod:`~neurde.solver.surrogate.solver`), its rollout, its model registry and the models
in :mod:`neurde.solver.surrogate.models`.
"""

# The built-in entries register as the package is imported, so a registry that a
# caller reads is full (neurde/config/plugins.py).
from neurde.solver.surrogate import plugins as _plugins  # noqa: E402, F401
