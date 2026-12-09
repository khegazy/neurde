# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Import the metric kernels of Neurde so that their decorators register them.

``neurde.config.components.metric_terms`` loads this module by the ``plugins.py``
convention of the repository, because a config validates the ``params`` of a term
before anything imports the kernels. Nothing else imports it by name.
"""

from neurde.evaluation.metrics import (  # noqa: F401
    pointwise,
    spectral,
    stabilizer,
    thermodynamic,
)
