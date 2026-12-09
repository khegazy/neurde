# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Export the scaling and sweep campaign specs, manifests and trial helpers.

The scaling exports are ``CampaignSpec``, ``CampaignManifest`` and the functions that
load a spec, build a manifest and print it. The sweep exports are ``SweepConfig``,
``RunResult`` and the functions that load a sweep spec and render its overrides. Grid
campaigns are in ``neurde.campaigns.grid``.
"""

from neurde.campaigns.scaling import (
    CampaignManifest,
    CampaignSpec,
    build_manifest,
    load_campaign_spec,
    print_manifest_summary,
)
from neurde.campaigns.sweep import (
    RunResult,
    SweepConfig,
    load_sweep_spec,
    params_to_overrides,
    read_run_result,
    render_override,
)

__all__ = [
    "CampaignManifest",
    "CampaignSpec",
    "SweepConfig",
    "RunResult",
    "build_manifest",
    "load_campaign_spec",
    "load_sweep_spec",
    "params_to_overrides",
    "print_manifest_summary",
    "read_run_result",
    "render_override",
]
