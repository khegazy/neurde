# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The layout constants of a rollout file: groups, suffixes and format bounds.

The readers, the writers, the coarse-graining stores and `neurde/apps/visualize.py`
import it. It imports nothing from `neurde.fields`, so all of them share one layout and
no import cycle forms. `attrs.py` holds the attribute names, and this file holds the
group names and the file names.
"""

from __future__ import annotations

from neurde.config.common.rollout_backends import ROLLOUT_BACKEND_REGISTRY

OBSERVABLES_DISK_GROUP = "observables"
MESOSCOPIC_DISK_GROUP = "mesoscopic"
DISTS_DISK_GROUP = f"{MESOSCOPIC_DISK_GROUP}/dists"
FORCING_DISK_GROUP = "forcing"
OBSTACLES_DISK_GROUP = "obstacles"
BOUNDARY_DISK_GROUP = "boundary"
TIME_DISK_GROUP = "time"
IC_ROOT = "initial_conditions"
GEOMETRY_DISK_GROUP = "geometry"

# The groups whose datasets carry the time axis of the rollout. Everything else at the
# file root, such as initial conditions and obstacle geometry, is written once. It never
# grows or shrinks with the rollout.
TIME_SERIES_DISK_GROUPS = (
    OBSERVABLES_DISK_GROUP,
    MESOSCOPIC_DISK_GROUP,
    FORCING_DISK_GROUP,
    OBSTACLES_DISK_GROUP,
    BOUNDARY_DISK_GROUP,
    TIME_DISK_GROUP,
)

# The suffixes of the two backends that Neurde reads, as the backends register them.
# Grouped rollouts are HDF5. The suffix ``.vtkhdf`` is a ParaView file-association alias
# only.
HDF5_ROLLOUT_SUFFIXES = frozenset(ROLLOUT_BACKEND_REGISTRY["hdf5"].suffixes)
ADIOS2_ROLLOUT_SUFFIXES = frozenset(ROLLOUT_BACKEND_REGISTRY["adios2"].suffixes)
ROLLOUT_SUFFIXES = HDF5_ROLLOUT_SUFFIXES | ADIOS2_ROLLOUT_SUFFIXES
PARAVIEW_VTKHDF_ROLLOUT_NAME = "rollout.vtkhdf"

# The HDF5 format bounds of every rollout file that neurde writes. On HDF5 2.x, "latest"
# writes layout message version 5 for any filtered (compressed) chunked dataset. The
# HDF5 1.14 inside the VTK and ParaView builds cannot decode that version. The value
# v114 is the newest format that those libraries read. The pair gives both bounds,
# because a single value sets only the low bound and leaves the high bound at "latest".
ROLLOUT_HDF5_LIBVER = ("v114", "v114")
