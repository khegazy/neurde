# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Plan scaling campaigns: the spec, the family table and the manifest.

The package exports ``CampaignSpec`` with ``load_campaign_spec``, ``get_family``, and
``CampaignManifest`` with ``build_manifest`` and ``print_manifest_summary``. The
analysis of finished campaigns is in ``neurde.campaigns.scaling.analysis``.
"""

from neurde.campaigns.scaling.campaign_schema import CampaignSpec, load_campaign_spec
from neurde.campaigns.scaling.families import get_family
from neurde.campaigns.scaling.manifest import (
    CampaignManifest,
    build_manifest,
    print_manifest_summary,
)

__all__ = [
    "CampaignManifest",
    "CampaignSpec",
    "build_manifest",
    "get_family",
    "load_campaign_spec",
    "print_manifest_summary",
]
