# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.logging.log_tags`: the semantic console tag a component family prints
under."""

from __future__ import annotations

from neurde.logging.log_tags import LogTag, log_tag_for_component_family


def test_a_component_family_maps_to_its_tag_and_an_unknown_one_to_unknown() -> None:
    assert log_tag_for_component_family("finite_volume") == LogTag.FINITE_VOLUME
    assert log_tag_for_component_family("unknown") == "[unknown]"
