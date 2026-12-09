# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/config/components/io.py`: the ``io`` block schema, with its declared ``viz``
bag and unknown top-level keys refused."""

from __future__ import annotations

import pytest
from neurde.config.components.io import IOConfig
from pydantic import ValidationError


def test_io_config_accepts_viz_bag() -> None:
    io = IOConfig.model_validate(
        {
            "backend": "hdf5",
            "viz": {"vtkhdf_sidecar": True, "time_stride": 2},
        }
    )
    assert io.viz == {"vtkhdf_sidecar": True, "time_stride": 2}


def test_io_config_rejects_unknown_top_level_key() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        IOConfig.model_validate({"backend": "hdf5", "not_a_real_io_key": True})


def test_a_burst_cannot_be_longer_than_its_period() -> None:
    assert IOConfig().save_burst == 1
    assert IOConfig(save_every_n=5, save_burst=5).save_burst == 5
    with pytest.raises(ValidationError, match="save_burst"):
        IOConfig(save_every_n=5, save_burst=6)
    with pytest.raises(ValidationError, match="save_burst"):
        IOConfig(save_every_n=1, save_burst=2)
