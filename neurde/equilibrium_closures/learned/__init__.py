# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The learned equilibria: a neural method and a renormalization.

``LearnedEquilibrium`` builds the input features, runs a method and renormalizes its
output to equilibrium populations. The methods are ``mlp``, ``cnn_lambda``,
``vit_lambda`` and the MHD ``mhd_g_methods``. The renormalizations are in
``renormalization.py`` and ``vector_renormalization.py``.
"""
