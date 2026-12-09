# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Merging continuum source dictionaries (neurde/forcing/merge.py)."""

from __future__ import annotations

import pytest
import torch
from neurde.forcing.merge import merge_continuum_sources


def test_merge_continuum_sources_sums_matching_keys() -> None:
    a = torch.ones(2, 3, 2)
    b = torch.full((2, 3, 2), 2.0)

    merged = merge_continuum_sources({"momentum": a}, {"momentum": b})

    torch.testing.assert_close(merged["momentum"], torch.full((2, 3, 2), 3.0))


def test_merge_rejects_unknown_source_key() -> None:
    with pytest.raises(NotImplementedError, match="custom"):
        merge_continuum_sources({"custom": torch.zeros(1)})
