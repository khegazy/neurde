# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The time stepping of a finite-volume solver: the backup and the CFL trial-loop policy.

The package holds the backup that a refused trial rolls back to and the policy that
proposes, judges and recovers a step.
"""
