# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The sidecar writers that make a rollout file viewable in ParaView and other viewers.

The package offers the VTKHDF sidecar writer, its config and the config parser. The HDF5
writer imports it when ``io.viz.vtkhdf_sidecar`` is on.
"""

from __future__ import annotations

from neurde.io.rollout.viz.vtkhdf_sidecar import (
    RolloutVtkHdfSidecarWriter,
    VtkHdfSidecarConfig,
    ensure_rollout_vtkhdf_hardlink,
    vtkhdf_sidecar_config_from_io,
)

__all__ = [
    "RolloutVtkHdfSidecarWriter",
    "VtkHdfSidecarConfig",
    "ensure_rollout_vtkhdf_hardlink",
    "vtkhdf_sidecar_config_from_io",
]
