# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.scaling.families`: the family registry."""

from __future__ import annotations

import pytest
from neurde.campaigns.scaling.families import get_family


def test_get_family_default_learned_closure() -> None:
    assert get_family().name == "learned_closure_mlp"
    assert get_family("stabilizer_deq").name == "stabilizer_deq"
    with pytest.raises(ValueError, match="scaling family must be one of"):
        get_family("not_a_family")
