# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Nested-dict helpers (`neurde.utils.dict_utils`)."""

from __future__ import annotations

from neurde.utils.dict_utils import find_key_nested


def test_a_key_found_in_a_child_is_returned() -> None:
    assert find_key_nested({"a": {"b": {"u": 3}}}, "u") == 3


def test_the_first_value_in_pre_order_wins() -> None:
    root = {"outer": {"u": 1}, "list": [{"u": 2}], "u": 0}

    assert find_key_nested(root, "u") == 0
    assert find_key_nested({"outer": {"u": 1}, "list": [{"u": 2}]}, "u") == 1


def test_a_none_value_counts_as_absent_at_the_root_and_in_a_child() -> None:
    assert find_key_nested({"u": None, "a": {"u": 5}}, "u") == 5
    assert find_key_nested({"a": {"u": None}, "b": {"u": 6}}, "u") == 6
    assert find_key_nested({"a": {"u": None}, "b": [{"u": 7}]}, "u") == 7


def test_a_missing_key_and_a_missing_root_give_none() -> None:
    assert find_key_nested({"a": {"u": None}}, "u") is None
    assert find_key_nested(None, "u") is None
