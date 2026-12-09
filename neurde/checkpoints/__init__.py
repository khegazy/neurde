# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The weight files of a run and the state files of a simulation.

``files`` names a checkpoint file. ``store`` writes and reads the files of one
directory. ``interface`` checks a file against the component that loads it. ``site`` and
``component`` bind a store to a learned component. ``simulation`` holds the files from
which a simulation resumes.
"""
