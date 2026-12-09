# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The runtime control spine from tracks to actions.

Tracks drive bindings, alarms feed signals, and signals queue actions. The package
builds the spine from the ``runtime_control`` block of a case and steps it after each
accepted step.
"""
