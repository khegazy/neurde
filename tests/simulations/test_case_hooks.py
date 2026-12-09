# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Every case is served by exactly one registered initializer, and its
``initial_conditions`` block is the one that initializer declares."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml
from neurde.config.project import Project, load_group_module
from neurde.initialization.hooks import initializers_of, verifiers_of
from neurde.utils.importlib import load_python_module


def _cases(group: Path) -> Iterator[tuple[str, dict[str, object]]]:
    for path in sorted(group.glob("*.yaml")):
        case = yaml.safe_load(path.read_text())
        if isinstance(case, dict) and "id" in case:
            yield str(case["id"]), case


def _simulates(case: dict[str, object]) -> bool:
    """A case trained from synthetic data has no state to paint."""
    return not str(case["id"]).endswith("_synthetic_pretrain")


_GROUPS = sorted(
    group.name
    for group in Project.current().simulations.iterdir()
    if (group / "initialize.py").is_file()
)


@pytest.mark.parametrize("group", _GROUPS)
def test_every_case_has_one_initializer_and_every_initializer_a_case(
    group: str,
) -> None:
    registered = initializers_of(load_group_module(group, "initialize"))
    cases = {
        case_id
        for case_id, case in _cases(Project.current().simulations / group)
        if _simulates(case)
    }

    assert cases - registered.keys() == set(), "a case no initializer serves"
    assert registered.keys() - cases == set(), "an initializer for no case"


@pytest.mark.parametrize("group", _GROUPS)
def test_every_cases_initial_conditions_validate_against_its_initializer(
    group: str,
) -> None:
    registered = initializers_of(load_group_module(group, "initialize"))
    for case_id, case in _cases(Project.current().simulations / group):
        if case_id in registered:
            block = case.get("initial_conditions")
            assert registered[case_id].validate(
                block if isinstance(block, dict) else {}, case=case_id
            )


@pytest.mark.parametrize(
    "group",
    sorted(p.parent.name for p in Project.current().simulations.glob("*/verify.py")),
)
def test_every_verifier_serves_a_case_of_its_group(group: str) -> None:
    verifiers = verifiers_of(
        load_python_module(
            Project.current().simulations / group / "verify.py",
            module_name_prefix="neurde_verify_contract",
            cache=False,
        )
    )
    cases = {case_id for case_id, _ in _cases(Project.current().simulations / group)}
    assert verifiers.keys() <= cases
