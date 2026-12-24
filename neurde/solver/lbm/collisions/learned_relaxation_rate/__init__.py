# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The collision that relaxes as BGK does, at a rate that a network predicts per cell.

The base ``LearnedRelaxationRate`` is in ``learned_relaxation_rate.py``, and each method
has its own module, such as ``tau_net.py``. The folder has no ``numeric/`` or
``learned/`` split, because every realization learns.
"""
