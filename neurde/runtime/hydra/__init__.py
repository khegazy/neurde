# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hydra composition and preflight for the runtime entry points.

The package composes a run config from a project's presets, finalizes it and builds the
Hydra app that each ``neurde.apps`` module runs.
"""
