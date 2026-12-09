# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The training loop of a run: its trainer, its members and its build step.

``train.py`` holds the trainer, ``build.py`` wires it, and the other modules hold the
members it delegates to: cadence, checkpoints, validation, snapshots, metrics and
clipping. The package exports no names. Import from the module that holds the one you
need.
"""
