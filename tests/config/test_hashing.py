# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/config/hashing.py`: the content hash of a config, and what it ignores."""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given
from neurde.config.hashing import get_config_hash
from neurde.config.physics.mhd import MhdPhysicsConfig
from neurde.config.physics.shallow_water import ShallowWaterPhysicsConfig
from neurde.config.physics.weakly_compressible_isothermal_fluids import (
    WeaklyCompressiblePhysicsConfig,
)
from neurde.config.plain import to_plain_dict
from tests.support import strategies as st_k


@pytest.mark.property
@given(payloads=st_k.none_leaf_payloads())
def test_the_hash_ignores_none_leaves_at_any_depth(
    payloads: tuple[dict[str, object], dict[str, object]],
) -> None:
    clean, noisy = payloads
    assert get_config_hash(noisy) == get_config_hash(clean)


@pytest.mark.property
@given(payloads=st_k.none_leaf_payloads(), digest_size=st_k.step_counts(maximum=16))
def test_the_same_payload_gives_the_same_hash_of_the_requested_length(
    payloads: tuple[dict[str, object], dict[str, object]], digest_size: int
) -> None:
    clean, _ = payloads
    digest = get_config_hash(clean, digest_size=digest_size)
    assert digest == get_config_hash(dict(clean), digest_size=digest_size)
    assert len(digest) == 2 * digest_size


def test_hash_can_include_none_values_when_requested() -> None:
    base = {"type": "BGK"}
    with_nullable = {"type": "BGK", "new_option": None}

    assert get_config_hash(base, exclude_none=False) != get_config_hash(
        with_nullable, exclude_none=False
    )


@pytest.mark.parametrize(
    ("config_type", "physics_type"),
    [
        (WeaklyCompressiblePhysicsConfig, "weakly_compressible_isothermal_fluids"),
        (ShallowWaterPhysicsConfig, "shallow_water"),
        (MhdPhysicsConfig, "mhd"),
    ],
)
def test_absent_and_explicit_none_configs_serialize_and_hash_identically(
    config_type: type[
        WeaklyCompressiblePhysicsConfig | ShallowWaterPhysicsConfig | MhdPhysicsConfig
    ],
    physics_type: str,
) -> None:
    kind: dict[str, Any] = {"type": physics_type}
    absent = config_type(**kind)
    explicit_none = config_type(**kind, forcing_term=None)
    forced = config_type(**kind, forcing_term={"type": "linear", "rate": 0.25})

    absent_plain = to_plain_dict(absent)
    explicit_none_plain = to_plain_dict(explicit_none)
    forced_plain = to_plain_dict(forced)
    assert absent_plain == explicit_none_plain
    assert "forcing_term" not in absent_plain
    assert forced_plain["forcing_term"] == {"type": "linear", "rate": 0.25}
    assert get_config_hash(absent) == get_config_hash(explicit_none)
    assert get_config_hash(absent_plain) == get_config_hash(explicit_none_plain)
    assert get_config_hash(absent) != get_config_hash(forced)
    assert get_config_hash(absent_plain) != get_config_hash(forced_plain)
