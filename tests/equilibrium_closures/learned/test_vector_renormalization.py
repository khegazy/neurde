# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The renormalization of a vector-valued learned equilibrium
(`neurde.equilibrium_closures.learned.vector_renormalization`): the magnetic population's
network output is its equilibrium."""

from __future__ import annotations

import pytest
import torch
from neurde.equilibrium_closures.learned.vector_renormalization import (
    VectorIdentity,
    get_vector_equilibrium_renormalization,
)
from tests.support.physics import lattice


def test_the_identity_hands_the_network_output_over_as_the_equilibrium() -> None:
    d2q9 = lattice("D2Q9")
    renormalization = get_vector_equilibrium_renormalization("identity")(
        lattice=d2q9,
        physics_parameters={},
        label="H",
    )
    raw = torch.randn(1, 2, 9, 3, 3, dtype=torch.float64)

    equilibrium, extra = renormalization(raw, {})

    assert isinstance(renormalization, VectorIdentity)
    assert equilibrium is raw and extra == {}


def test_a_renormalization_that_is_not_registered_names_the_ones_that_are() -> None:
    with pytest.raises(ValueError, match="'softmax'.*identity"):
        get_vector_equilibrium_renormalization("softmax")
