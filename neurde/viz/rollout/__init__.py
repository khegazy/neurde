# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The unified visualization of grouped HDF5 and ADIOS2 rollouts, as snapshots and videos.

The package reads a rollout through its reader. It draws a snapshot through a figure backend and
a video through the encoder of ``neurde.viz.video``. It also draws the comparison video of a
paired forecast file. ``run_from_config`` is the entry point of the visualize app.
"""
