# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Storage backends of the rollout files: HDF5 and ADIOS2.

Each backend package holds the writers of one file format. ``recording.py`` defines the
contract of a recorder's backend and ``protocol.py`` the contracts of the bulk writers.
``neurde.config.common.rollout_backends`` defines the backend names and their order.
"""
