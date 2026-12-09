# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The halo that the continuum IBM needs on a sharded axis (neurde/ibm/dd.py)."""

from __future__ import annotations

import pytest
from neurde.ibm.dd import (
    required_continuum_ibm_halo,
    validate_continuum_ibm_halo_widths,
)
from tests.support.contexts import y_shard_domain


def test_required_halo_is_the_kernel_support_rounded_up() -> None:
    assert required_continuum_ibm_halo("cosine_1_5") == 2  # ceil(1.5)
    # The one-sided MLS upgrades the kernel to peskin_4, support 2.
    assert (
        required_continuum_ibm_halo(
            "cosine_1_5", transfer="onesided_mls", mls_basis="linear"
        )
        == 2
    )


def test_a_halo_narrower_than_the_support_is_refused() -> None:
    validate_continuum_ibm_halo_widths(y_shard_domain(halo_y=2), min_halo=2)

    with pytest.raises(ValueError, match="halo_width >= 2"):
        validate_continuum_ibm_halo_widths(y_shard_domain(halo_y=1), min_halo=2)
