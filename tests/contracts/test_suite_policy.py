# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The test-suite contract, enforced (``tests/README.md``).

One test per rule: the scanner in ``suite_scan`` lists every offender and the test fails
with the full list. There is no allowlist; a rule that lands with legacy offenders
brings its own baseline back (see ``tests/README.md``, "Changing the policy").
"""

from __future__ import annotations

from collections.abc import Iterable

import pytest
from tests.contracts import suite_scan as scan


def _report(rule: str, offenders: Iterable[str]) -> str:
    listed = "\n  ".join(sorted(offenders))
    return f"rule '{rule}' has offenders:\n  {listed}"


def test_rule_1_no_fakes_for_neurde_types() -> None:
    offenders = scan.fakes_for_neurde_types()
    assert not offenders, _report(
        "1: build the real object via tests/support; fakes of external systems live only in tests/support/externals.py",
        offenders,
    )


def test_rule_2_no_duplicate_builders_outside_support() -> None:
    offenders = scan.duplicate_builders()
    assert not offenders, _report(
        "2: move the helper into tests/support and import it", offenders
    )


def test_rule_3_no_private_imports_from_neurde() -> None:
    offenders = scan.private_imports()
    assert not offenders, _report(
        "3: test the public surface, or add a documented accessor in tests/support",
        offenders,
    )


def test_rule_3_no_private_attribute_reads() -> None:
    offenders = scan.private_attribute_reads()
    assert not offenders, _report(
        "3: read public attributes, or add a documented accessor in tests/support",
        offenders,
    )


def test_rule_4_no_for_testing_symbols_in_neurde() -> None:
    offenders = scan.for_testing_symbols_in_neurde()
    assert not offenders, _report(
        "4: production code may not exist for tests; drive the real entry point",
        offenders,
    )


def test_rule_4_no_dict_roundtrips_in_tests() -> None:
    offenders = scan.dict_roundtrips_in_tests()
    assert not offenders, _report(
        "4: read the typed attribute instead of as_mapping()/model_dump()/to_dict()",
        offenders,
    )


def test_rule_5_every_test_asserts_visibly() -> None:
    offenders = scan.tests_without_visible_assertion()
    assert not offenders, _report(
        "5: put at least one assert / pytest.raises / assert_close in the test body",
        offenders,
    )


def test_rule_7_no_platform_branches_in_tests() -> None:
    offenders = scan.platform_branches()
    assert not offenders, _report(
        "7: use the gpu / compile / slow markers instead of branching in the body",
        offenders,
    )


def test_rule_8_importorskip_only_for_declared_extras() -> None:
    offenders = scan.importorskip_of_core_dependencies()
    assert not offenders, _report(
        "8: core dependencies are always installed; import them directly", offenders
    )


def test_rule_9_skips_cite_an_issue() -> None:
    offenders = scan.skips_without_issue()
    assert not offenders, _report(
        "9: skip reasons name a docs/notes/ page, or the test is fixed or deleted",
        offenders,
    )


def test_rule_11_strategies_only_from_support() -> None:
    offenders = scan.hypothesis_strategies_outside_support()
    assert not offenders, _report(
        "11: define strategies in tests/support/strategies.py and import from there",
        offenders,
    )


def test_layout_test_dirs_mirror_neurde() -> None:
    offenders = scan.test_dirs_without_neurde_mirror()
    assert not offenders, _report(
        "layout: tests/<path> must mirror neurde/<path> (see tests/README.md Layout)",
        offenders,
    )


def test_layout_no_loose_modules_at_root() -> None:
    offenders = scan.loose_modules_at_tests_root()
    assert not offenders, _report(
        "layout: move into the mirrored package directory or tests/support", offenders
    )


def test_layout_no_empty_directories() -> None:
    offenders = scan.empty_test_dirs()
    assert not offenders, _report(
        "layout: delete the directory (a __pycache__ alone does not count)", offenders
    )


# --------------------------------------------------------------------------- #
# The scanners themselves: what each one must catch, and what it must let through
# --------------------------------------------------------------------------- #

NEURDE_IMPORT = "from neurde.simulation import walltime\nimport neurde.io as kio\n"


@pytest.mark.parametrize(
    "body",
    [
        "from unittest import mock\n\ndef f():\n    mock.patch('neurde.io.x')\n",
        "from unittest.mock import patch\n\ndef f():\n    patch('neurde.io.x')\n",
        "import unittest.mock\n\ndef f():\n    unittest.mock.patch('neurde.io.x')\n",
        "def f(monkeypatch):\n    monkeypatch.setattr('neurde.io.x', 1)\n",
        NEURDE_IMPORT
        + "def f(monkeypatch):\n    monkeypatch.setattr(walltime, 'x', 1)\n",
        NEURDE_IMPORT
        + "def f(monkeypatch):\n    monkeypatch.setattr(kio.Thing, 'x', 1)\n",
        NEURDE_IMPORT + "def f():\n    patch.object(walltime, 'x')\n",
        "class FakeSolver:\n    pass\n",
        "class _FakeSolver:\n    pass\n",
        "class _StubPhysics:\n    pass\n",
        "class _CaptureLog:\n    pass\n",
        "from unittest.mock import "
        + "Magic"
        + "Mock\n",  # spelled apart: the scan is textual
    ],
    ids=[
        "mock.patch",
        "patch",
        "unittest.mock.patch",
        "monkeypatch string",
        "monkeypatch neurde module",
        "monkeypatch neurde class",
        "patch.object",
        "Fake class",
        "_Fake class",
        "_Stub class",
        "_Capture class",
        "magic mock",
    ],
)
def test_rule_1_scanner_catches_stand_ins_for_neurde(body: str) -> None:
    assert scan.fakes_in_source("t.py", body)


@pytest.mark.parametrize(
    "body",
    [
        "import os\n\ndef f(monkeypatch):\n    monkeypatch.setattr(os, 'cpu_count', 1)\n",
        "def f(monkeypatch):\n    monkeypatch.setattr('os.cpu_count', 1)\n",
        "def f(monkeypatch):\n    monkeypatch.setenv('NEURDE_X', '1')\n",
        "class Ticks:\n    pass\n",
    ],
    ids=["external object", "external string", "environment", "plain helper class"],
)
def test_rule_1_scanner_lets_external_patches_through(body: str) -> None:
    assert not scan.fakes_in_source("t.py", body)


@pytest.mark.parametrize(
    "body",
    [
        "def f(x):\n    return getattr(x, '_cache')\n",
        "def f(x):\n    return getattr(x, '_cache', None)\n",
        "def f(x):\n    return x._cache\n",
    ],
)
def test_rule_3_scanner_catches_private_reads_in_every_form(body: str) -> None:
    assert scan.reads_private_attribute(body)


@pytest.mark.parametrize(
    "body",
    [
        "def f(x):\n    return getattr(x, 'public')\n",
        "import torch\n\ndef f():\n    return getattr(torch, '_C')\n",
        "def f(x):\n    return x.__class__\n",
    ],
)
def test_rule_3_scanner_lets_public_and_external_reads_through(body: str) -> None:
    assert not scan.reads_private_attribute(body)


@pytest.mark.parametrize(
    "body",
    [
        "import pytest\n\n@pytest.mark.skipif(True, reason='no gpu')\ndef test_a(): ...\n",
        "import pytest\n\n@pytest.mark.skip(reason='later')\ndef test_a(): ...\n",
        "import pytest\n\ndef test_a():\n    pytest.skip('not here')\n",
        "import pytest\n\nP = pytest.param(1, marks=pytest.mark.skipif(True, reason='x'))\n",
    ],
    ids=["skipif", "skip", "skip in body", "skipif in param"],
)
def test_rule_9_scanner_catches_skips_without_an_issue(body: str) -> None:
    assert scan.skips_in_source("t.py", body)


@pytest.mark.parametrize(
    "body",
    [
        "import pytest\n\n@pytest.mark.skipif(True, reason='docs/notes/issues/x.md')\ndef test_a(): ...\n",
        "import pytest\n\ndef test_a():\n    pytest.skip('docs/notes/issues/x.md: broken')\n",
        "import pytest\n\n@pytest.mark.xfail(reason='docs/notes/issues/x.md')\ndef test_a(): ...\n",
    ],
    ids=["skipif", "skip in body", "xfail"],
)
def test_rule_9_scanner_lets_a_skip_that_cites_an_issue_through(body: str) -> None:
    assert not scan.skips_in_source("t.py", body)


def test_rule_5_scanner_accepts_the_policy_tests_own_assertion_form() -> None:
    offenders = {
        key
        for key in scan.tests_without_visible_assertion()
        if key.startswith("tests/contracts/test_suite_policy.py::")
    }
    assert not offenders, _report("5: the policy tests assert visibly", offenders)
