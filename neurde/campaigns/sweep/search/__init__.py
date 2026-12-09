# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The adapters between a sweep and DeepHyper, Nevergrad and Optuna.

Each module imports its library when it first needs it, so no library is required to
import the package. ``neurde.campaigns.sweep.run`` imports the module that the backend of
the sweep names.
"""
