# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Import every scheme module so that each decorator registers its class.

``ensure_package_plugins("neurde.normalization")`` loads this module at the first lookup
(:func:`~neurde.normalization.scheme.normalization_class`).
"""

from . import batch, mean_center_std, robust_asinh  # noqa: F401
