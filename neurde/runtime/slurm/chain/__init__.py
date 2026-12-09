# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Slurm dependency chains: a pipeline of different stages, or one stage repeated.

The package exports the command line entry point :func:`main`.
"""

from neurde.runtime.slurm.chain.cli import main

__all__ = ["main"]
