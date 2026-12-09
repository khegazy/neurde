# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The one rule that reads an on/off environment variable (``neurde.utils.env``)."""

from __future__ import annotations

import pytest
from neurde.utils.env import env_flag

NAME = "NEURDE_TEST_SWITCH"


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "Yes", "on", " 1 "])
def test_a_true_word_turns_the_switch_on(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(NAME, value)

    assert env_flag(NAME) is True


@pytest.mark.parametrize("value", ["", "0", "false", "No", "off"])
def test_an_empty_or_false_word_leaves_the_switch_off(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(NAME, value)

    assert env_flag(NAME) is False


def test_an_unset_variable_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(NAME, raising=False)

    assert env_flag(NAME) is False


@pytest.mark.parametrize("value", ["2", "enable", "ture"])
def test_any_other_value_is_refused_by_name(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(NAME, value)

    with pytest.raises(ValueError, match=NAME):
        env_flag(NAME)
