# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The names of an input window's earlier frames: `neurde/fields/variables/lag.py`."""

from __future__ import annotations

import pytest
from neurde.fields.variables.lag import lag_label, unlagged


@pytest.mark.parametrize("name", ["F", "density", "velocity", "Feq"])
@pytest.mark.parametrize("lag", [1, 2, 11])
def test_a_lagged_name_is_unlagged_to_the_variable_it_copies(
    name: str, lag: int
) -> None:
    assert unlagged(lag_label(name, lag)) == name


@pytest.mark.parametrize(
    "name", ["F", "x_lag", "x_lag0", "lag1", "x_lag1y", "x_lagged"]
)
def test_any_other_name_is_its_own(name: str) -> None:
    assert unlagged(name) == name
