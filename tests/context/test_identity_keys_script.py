# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`scripts/identity_keys.py`: dump the dataset identity keys of the shipped cases and
diff two dumps, to name the cases a change moves."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from scripts.identity_keys import (
    CONCERNS,
    KeyRecord,
    diff_identity_keys,
    dump_identity_keys,
    main,
)
from tests.support.cases import MINIMAL_LBM_CASES


def _record(**changes: str) -> KeyRecord:
    base: KeyRecord = {concern: concern[0] * 6 for concern in CONCERNS}
    base["key"] = "k" * 6
    base["subdir"] = "exp/case/kkkkkk"
    return {**base, **changes}


def test_a_dumped_case_is_named_by_the_directory_its_composed_run_names() -> None:
    records = dump_identity_keys(MINIMAL_LBM_CASES)

    for case, record in records.items():
        assert record["subdir"] == f"{case}/{record['key']}"


def test_a_case_that_does_not_compose_is_recorded_with_its_error() -> None:
    records = dump_identity_keys(["testing/minimal", "testing/no_such_case"])

    assert "key" in records["testing/minimal"]
    assert "error" in records["testing/no_such_case"]
    assert "key" not in records["testing/no_such_case"]


def test_the_diff_names_the_concern_that_moved() -> None:
    before = {"a/x": _record(), "a/y": _record()}
    after = {"a/x": _record(numerics="n" * 5 + "!"), "a/y": _record()}

    assert diff_identity_keys(before, after) == ["moved    a/x: numerics"]


def test_the_diff_names_every_concern_and_the_directory_that_moved() -> None:
    before = {"a/x": _record()}
    after = {"a/x": _record(physics="p!", generator="g!", subdir="exp/case/other")}

    assert diff_identity_keys(before, after) == [
        "moved    a/x: physics, generator, subdir"
    ]


def test_the_diff_lists_added_removed_and_cases_that_stopped_composing() -> None:
    before = {"a/gone": _record(), "a/kept": _record(), "a/broke": _record()}
    after = {
        "a/new": _record(),
        "a/kept": _record(),
        "a/broke": {"error": "ValidationError: 1 validation error"},
    }

    assert diff_identity_keys(before, after) == [
        "changed  a/broke: composes -> ValidationError: 1 validation error",
        "removed  a/gone",
        "added    a/new",
    ]


def test_identical_dumps_have_an_empty_diff() -> None:
    dump = {"a/x": _record(), "a/y": {"error": "E: e"}}

    assert diff_identity_keys(dump, dict(dump)) == []


def test_the_command_line_dumps_then_diffs_and_exits_1_only_when_a_key_moved(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before, after = tmp_path / "before.json", tmp_path / "after.json"
    assert main(["dump", str(before), "testing/minimal"]) == 0
    assert main(["dump", str(after), "testing/minimal"]) == 0
    capsys.readouterr()

    assert main(["diff", str(before), str(after)]) == 0
    assert capsys.readouterr().out.strip() == "no identity moved"

    moved = json.loads(after.read_text())
    moved["testing/minimal"]["physics"] = "moved!"
    after.write_text(json.dumps(moved))

    assert main(["diff", str(before), str(after)]) == 1
    assert capsys.readouterr().out.strip() == "moved    testing/minimal: physics"
