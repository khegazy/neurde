# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.sweep.schema`: a sweep parameter has exactly one domain."""

from __future__ import annotations

import pytest
from neurde.campaigns.sweep.schema import ParameterSpec


def test_parameter_spec_requires_one_domain() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        ParameterSpec()

    with pytest.raises(ValueError, match="exactly one"):
        ParameterSpec(values=[1], range=(0, 1))
