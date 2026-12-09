# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The page ``docs/api/forcing.qmd`` says what its cells and its plugin do.

The cells run as in ``test_tutorial_cells``. The plugin recipe of the page is a static block, so
the test takes the block out of the page text and runs it, with the clean-up that a plugin
test needs: a plugin left in the registries would stay for the rest of the session.
Both registries are plain dicts in ``neurde.api.forcing``, so the clean-up pops the tag
from ``FORCING_CONFIGS.models`` and ``FORCING_REGISTRY``.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from neurde.api.forcing import (
    FORCING_CONFIGS,
    FORCING_REGISTRY,
    ConstantForcingTermConfig,
    ForcingLaw,
    LeafForcingTerm,
    SumForcingTermConfig,
    forcing_law_class,
    list_forcing_types,
)
from pydantic import ValidationError
from tests.contracts.test_tutorial_cells import API_GUIDES, run_cells
from tests.support.assertions import narrow

PAGE = API_GUIDES / "forcing.qmd"
TAG = "gravity"
ACCELERATION = 0.5
BLOCK = re.compile(
    r"^```python\n(# plugin: gravity\n.*?)^```", re.DOTALL | re.MULTILINE
)
StepForced = Callable[..., tuple[ForcingLaw[Any], dict[str, Any]]]


def plugin_source() -> str:
    """The code of the plugin block of the page."""
    found = BLOCK.findall(PAGE.read_text())
    assert len(found) == 1, "the page holds exactly one plugin block"
    return found[0]


@contextmanager
def registered_plugin() -> Generator[dict[str, object]]:
    """Run the plugin block, and take what it registered away after."""
    namespace: dict[str, object] = {"__name__": "plugin_gravity"}
    try:
        source = compile(
            plugin_source(), "api-forcing plugin", "exec", dont_inherit=True
        )
        exec(source, namespace)  # noqa: S102
        yield namespace
    finally:
        FORCING_CONFIGS.models.pop(TAG, None)
        FORCING_REGISTRY.pop(TAG, None)


@pytest.fixture(scope="module")
def page() -> dict[str, object]:
    """The namespace that the cells of the page leave."""
    return run_cells(PAGE.read_text(), PAGE.stem)


@pytest.fixture
def gravity() -> Iterator[dict[str, object]]:
    """The plugin of the page, registered for one test."""
    with registered_plugin() as namespace:
        yield namespace


def stepped(page: dict[str, object], forcing: object) -> tuple[float, float]:
    """The mean velocity and the time of the page's run under *forcing*."""
    step_forced = cast(StepForced, page["step_forced"])
    _, observables = step_forced(forcing)
    return (
        float(observables["velocity"][0, 0].mean()),
        float(observables["time"]),
    )


def test_a_constant_force_gives_the_gas_its_velocity_per_unit_time(
    page: dict[str, object],
) -> None:
    constant = narrow(page["constant"], ConstantForcingTermConfig)
    law = narrow(page["law"], ForcingLaw)

    assert type(law).__name__ == "ConstantForcing"
    assert sorted(law.channels) == ["momentum"]
    assert float(cast(float, page["speed"])) == pytest.approx(
        constant.force[0] * float(cast(float, page["time"])), rel=1e-6
    )
    unforced = cast(dict[str, Any], page["unforced"])
    assert float(unforced["velocity"].abs().max()) < 1e-12


def test_the_sum_of_two_constants_gains_the_sum_of_their_forces(
    page: dict[str, object],
) -> None:
    law_sum = narrow(page["law_sum"], ForcingLaw)
    speed, time = stepped(page, {"type": "constant", "force": [0.5]})
    summed = cast(dict[str, Any], page["summed"])

    assert type(law_sum).__name__ == "SumForcing"
    assert float(summed["velocity"][0, 0].mean()) == pytest.approx(speed, rel=1e-9)
    assert speed == pytest.approx(0.5 * time, rel=1e-6)


def test_the_refusals_of_the_page_are_the_ones_it_prints(
    page: dict[str, object],
) -> None:
    refusals = cast(dict[str, Callable[[], object]], page["refusals"])
    messages: dict[str, str] = {}
    for name, build in refusals.items():
        with pytest.raises(ValidationError) as caught:
            build()
        messages[name] = caught.value.errors()[0]["msg"]

    assert messages["rate below zero"] == "Input should be greater than 0"
    assert "at least 2 items" in messages["one term in a sum"]
    assert "not one that this block takes" in messages["a multipole in a sum"]
    assert "a sum states it, not a term" in messages["centering on a term"]


def test_the_plugin_block_registers_one_tag_in_both_registries(
    gravity: dict[str, object],
) -> None:
    config = narrow(gravity["GravityForcingTermConfig"], type)

    assert FORCING_CONFIGS.models[TAG] is config
    assert issubclass(config, LeafForcingTerm)
    assert forcing_law_class(TAG) is gravity["GravityForcing"]
    assert FORCING_REGISTRY[TAG] is gravity["GravityForcing"]
    assert TAG in list_forcing_types()
    assert list_forcing_types() == sorted(FORCING_REGISTRY)


def test_the_built_in_laws_register_when_the_first_lookup_loads_them() -> None:
    assert forcing_law_class("constant").__name__ == "ConstantForcing"
    assert list_forcing_types() == sorted(FORCING_CONFIGS.models)
    with pytest.raises(ValueError, match="Unknown forcing_term type 'nope'") as caught:
        forcing_law_class("nope")
    assert "the registered ones are ['constant'" in str(caught.value)
    assert "`plugins:`" in str(caught.value)


def test_a_fresh_interpreter_holds_no_law_until_the_first_lookup() -> None:
    probe = (
        "import json, neurde.api.forcing as m;"
        "before = [sorted(m.FORCING_REGISTRY), m.list_forcing_types()];"
        "m.forcing_law_class('constant');"
        "print(json.dumps([before, sorted(m.FORCING_REGISTRY), sorted(m.FORCING_CONFIGS.models)]))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
        check=True,
    )

    before, after, configured = json.loads(result.stdout)
    assert before == [[], []]
    assert after == configured


def test_the_plugin_law_pulls_the_gas_down_at_the_stated_acceleration(
    page: dict[str, object], gravity: dict[str, object]
) -> None:
    del gravity
    speed, time = stepped(page, {"type": TAG, "acceleration": ACCELERATION})
    pushed, _ = stepped(page, {"type": "constant", "force": [-ACCELERATION]})

    assert speed == pytest.approx(-ACCELERATION * time, rel=1e-6)
    assert speed == pytest.approx(pushed, rel=1e-9)


def test_the_plugin_law_is_a_term_of_a_sum_that_a_constant_cancels(
    page: dict[str, object], gravity: dict[str, object]
) -> None:
    del gravity
    terms = [
        {"type": TAG, "acceleration": ACCELERATION},
        {"type": "constant", "force": [ACCELERATION]},
    ]
    law, observables = cast(StepForced, page["step_forced"])(
        {"type": "sum", "terms": terms}
    )

    assert type(law).__name__ == "SumForcing"
    assert float(observables["velocity"].abs().max()) < 1e-9
    assert [
        term.type
        for term in SumForcingTermConfig.model_validate(
            {"type": "sum", "terms": terms}
        ).terms
    ] == [
        TAG,
        "constant",
    ]


def test_the_plugin_refuses_what_the_page_says_it_refuses(
    page: dict[str, object], gravity: dict[str, object]
) -> None:
    config = cast(Callable[..., object], gravity["GravityForcingTermConfig"])
    with pytest.raises(ValidationError):
        config(acceleration=0.0)
    with pytest.raises(ValidationError):
        config(acceleration=1.0, axis=-1)

    step_forced = cast(StepForced, page["step_forced"])
    with pytest.raises(ValueError, match="gravity axis 3 is not one of 1 axes"):
        step_forced({"type": TAG, "acceleration": 1.0, "axis": 3})


def test_the_plugin_leaves_no_trace_once_it_is_taken_away() -> None:
    with registered_plugin():
        assert TAG in FORCING_CONFIGS.models

    assert TAG not in FORCING_CONFIGS.models
    assert TAG not in FORCING_REGISTRY
    assert TAG not in list_forcing_types()
    with pytest.raises(ValueError, match="Unknown forcing_term type 'gravity'"):
        forcing_law_class(TAG)


def test_the_force_of_the_law_is_a_buffer_of_the_host_precision(
    gravity: dict[str, object], page: dict[str, object]
) -> None:
    del gravity
    law, _ = cast(StepForced, page["step_forced"])({"type": TAG, "acceleration": 2.0})

    force = narrow(getattr(law, "force"), torch.Tensor)  # noqa: B009
    assert force.tolist() == [[[-2.0]]]
    assert "force" not in law.state_dict()
