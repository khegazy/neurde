# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The page ``docs/api/collisions.qmd`` says what its cells and its plugins do.

The cells run as in ``test_tutorial_cells``. The plugin recipes of the page are static
blocks, so the test takes each block out of the page text and runs it, with the clean-up
that a plugin test needs: a plugin left in the registries would stay for the rest of the
session.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from typing import Any, cast

import pytest
import torch
from neurde.api.collisions import (
    COLLISION_CONFIGS,
    COLLISION_REGISTRY,
    BaseCollision,
    BaseStabilizer,
    CollisionConfigBase,
    EntropicBGKCollision,
    NumericCollision,
    list_collision_types,
    register_collision,
)
from neurde.api.core import Fields
from pydantic import ValidationError
from tests.contracts.suite_scan import REPO_ROOT
from tests.contracts.test_tutorial_cells import API_GUIDES, run_cells
from tests.support.assertions import narrow

PAGE = API_GUIDES / "collisions.qmd"
COLLISION_TAG = "tempered_bgk"
METHOD_TAG = "fixed_scale"
COLLISION_KEY = (COLLISION_TAG, None)
METHOD_KEY = ("entropic", METHOD_TAG)
SCALE = 1.5
CELLS = 16 * 16
NUMERIC = [
    ("BGK", None),
    ("KBC", "closed_form"),
    ("MRT", None),
    ("entropic", "entropy_limiter"),
    ("entropic", "newton"),
    ("entropic", "piecewise"),
]
LEARNED = [
    ("entropic", "cnn"),
    ("entropic", "deq"),
    ("entropic", "entropy_root_deq"),
    ("entropic", "mlp"),
    ("entropic", "native_deq"),
    ("entropic", "paper_entropy_root_deq"),
    ("entropic", "swin"),
    ("entropic", "unet"),
    ("entropic", "vit"),
    ("learned", "corbetta"),
]
"""The built-in pairs that a case may state, and the ones of a task's model."""
StepCollision = Callable[..., tuple[BaseCollision[Any], Fields]]


def plugin_source(tag: str) -> str:
    """The code of the plugin block of the page that is marked *tag*."""
    block = re.compile(
        rf"^```python\n(# plugin: {tag}\n.*?)^```", re.DOTALL | re.MULTILINE
    )
    found = block.findall(PAGE.read_text())
    assert len(found) == 1, f"the page holds exactly one plugin block for {tag}"
    return found[0]


@contextmanager
def registered_plugins() -> Generator[dict[str, dict[str, object]]]:
    """Run the plugin blocks, and take what they registered away after."""
    namespaces: dict[str, dict[str, object]] = {}
    try:
        for tag in (COLLISION_TAG, METHOD_TAG):
            namespace: dict[str, object] = {"__name__": f"plugin_{tag}"}
            source = compile(
                plugin_source(tag),
                f"api-collisions plugin {tag}",
                "exec",
                dont_inherit=True,
            )
            exec(source, namespace)  # noqa: S102
            namespaces[tag] = namespace
        yield namespaces
    finally:
        for key in (COLLISION_KEY, METHOD_KEY):
            if key in COLLISION_CONFIGS.models:
                COLLISION_CONFIGS.unregister(key)
            COLLISION_REGISTRY.pop(key, None)


@pytest.fixture(scope="module")
def page() -> dict[str, object]:
    """The namespace that the cells of the page leave."""
    return run_cells(PAGE.read_text(), PAGE.stem)


@pytest.fixture
def plugins() -> Iterator[dict[str, dict[str, object]]]:
    """The plugins of the page, registered for one test."""
    with registered_plugins() as namespaces:
        yield namespaces


def stepped(page: dict[str, object], collision: object) -> tuple[Any, Fields]:
    """The collision that the solver built, and the fields after the page's run."""
    return cast(StepCollision, page["step_collision"])(collision)


def test_the_registries_hold_the_pairs_that_the_page_lists(
    page: dict[str, object],
) -> None:
    assert list_collision_types() == sorted(
        NUMERIC + LEARNED, key=lambda key: (key[0], key[1] or "")
    )
    assert page["numeric"] == NUMERIC
    assert page["learned"] == LEARNED
    assert set(COLLISION_CONFIGS.models) == set(COLLISION_REGISTRY)


def test_the_blocks_of_the_page_validate_into_the_model_that_their_pair_selects(
    page: dict[str, object],
) -> None:
    mrt = page["mrt"]
    kbc = page["kbc"]

    assert type(mrt).__name__ == "MRTCollision"
    assert getattr(mrt, "sigma") == 0.98  # noqa: B009
    assert type(kbc).__name__ == "KBCClosedFormCollision"
    assert getattr(kbc, "rule") == "entropic"  # noqa: B009
    assert type(page["entropic"]).__name__ == "EntropicNewtonCollision"
    assert getattr(page["entropic"], "max_iterations") == 20  # noqa: B009
    assert getattr(page["entropic"], "tol") is None  # noqa: B009


def test_the_refusals_of_the_page_are_the_ones_it_prints(
    page: dict[str, object],
) -> None:
    refusals = cast(dict[str, Callable[[], object]], page["refusals"])
    refusal = cast(Callable[[ValueError], str], page["refusal"])
    messages: dict[str, str] = {}
    for name, build in refusals.items():
        with pytest.raises(ValueError) as caught:
            build()
        messages[name] = refusal(caught.value)

    assert "('BGK', 'newton')" in messages["a method on BGK"]
    assert "('KBC', 'newton')" in messages["the method of another collision"]
    assert "('entropic', None)" in messages["an entropic block with no method"]
    assert messages["a Newton method with no populations"] == "Field required"
    assert "set basis: central_hermite" in messages["sigma off the central basis"]
    assert "MRT rates must lie in (0, 2)" in messages["a rate outside (0, 2)"]
    assert messages["a key BGK does not read"] == "Extra inputs are not permitted"


def test_a_case_of_the_page_refuses_a_learned_method(page: dict[str, object]) -> None:
    lbm_run = cast(Callable[[object], object], page["lbm_run"])

    with pytest.raises(ValueError, match="numeric collision"):
        lbm_run({"type": "entropic", "method": "mlp", "layer_widths": [-1, 8, 1]})


def test_each_collision_of_the_page_runs_with_the_stabilizer_of_its_pair(
    page: dict[str, object],
) -> None:
    runs = cast(dict[str, tuple[BaseCollision[Any], Fields]], page["runs"])
    expected = {
        "BGK": ("BGK", "NumericBGK", "all", False),
        "entropic": ("EntropicBGK", "EntropicNewtonRaphson", "all", True),
        "MRT": ("MRT", "NumericBGK", "unsigned", False),
        "KBC": ("KBC", "KBCStabilizer", "mass", True),
    }

    assert set(runs) == set(expected)
    for name, (collision, fields) in runs.items():
        collision_class, stabilizer_class, relaxes, writes_scale = expected[name]
        assert type(collision).__name__ == collision_class
        assert type(collision.stabilizer).__name__ == stabilizer_class
        assert isinstance(collision, BaseCollision)
        assert isinstance(collision.stabilizer, BaseStabilizer)
        assert collision.relaxes == relaxes
        assert ("stability_scale" in fields.mesoscopic) is writes_scale


def test_the_mass_stays_and_the_four_speeds_agree_to_ten_thousandths(
    page: dict[str, object],
) -> None:
    runs = cast(dict[str, tuple[BaseCollision[Any], Fields]], page["runs"])
    speeds = []
    for _, fields in runs.values():
        density = fields.observables["density"][0, 0]
        speeds.append(float(fields.observables["velocity"][0, 0].abs().max()))
        assert float(density.sum()) == pytest.approx(CELLS, rel=1e-12)

    assert all(speed < 0.05 for speed in speeds)
    assert max(speeds) - min(speeds) < 1e-4


def test_an_entropic_collision_held_at_the_scale_of_plain_bgk_is_plain_bgk(
    page: dict[str, object],
) -> None:
    runs = cast(dict[str, tuple[BaseCollision[Any], Fields]], page["runs"])

    assert float(cast(float, page["gap"])) == 0.0
    assert "stability_scale" not in runs["BGK"][1].mesoscopic


def test_the_plugin_blocks_register_each_pair_in_both_registries(
    plugins: dict[str, dict[str, object]],
) -> None:
    collision_config = narrow(plugins[COLLISION_TAG]["TemperedBGKCollision"], type)
    method_config = narrow(plugins[METHOD_TAG]["EntropicFixedScaleCollision"], type)

    assert COLLISION_CONFIGS.models[COLLISION_KEY] is collision_config
    assert issubclass(collision_config, CollisionConfigBase)
    assert issubclass(collision_config, NumericCollision)
    assert COLLISION_REGISTRY[COLLISION_KEY] is plugins[COLLISION_TAG]["TemperedBGK"]
    assert COLLISION_CONFIGS.models[METHOD_KEY] is method_config
    assert issubclass(method_config, EntropicBGKCollision)
    assert issubclass(method_config, NumericCollision)
    assert COLLISION_REGISTRY[METHOD_KEY] is plugins[METHOD_TAG]["FixedScale"]
    assert {COLLISION_KEY, METHOD_KEY} <= set(list_collision_types())


def test_the_plugin_method_relaxes_with_the_scale_that_it_writes(
    page: dict[str, object], plugins: dict[str, dict[str, object]]
) -> None:
    del plugins
    collision, fields = stepped(
        page, {"type": "entropic", "method": METHOD_TAG, "scale": SCALE}
    )
    time_scale = fields.mesoscopic["time_scale"]
    applied = fields.mesoscopic["momentum_time_scale"]

    assert type(collision).__name__ == "EntropicBGK"
    assert type(collision.stabilizer).__name__ == "FixedScale"
    scale = fields.mesoscopic["stability_scale"]
    assert (scale.shape[:2], scale.shape[-2:]) == ((1, 1), (16, 16))
    assert bool((scale == SCALE).all())
    torch.testing.assert_close(applied, (time_scale * 2.0 / SCALE).expand_as(applied))
    assert float(applied.mean()) == pytest.approx(
        float(time_scale.mean()) * 4.0 / 3.0, rel=1e-12
    )


def test_the_plugin_collision_with_no_method_is_plain_bgk(
    page: dict[str, object], plugins: dict[str, dict[str, object]]
) -> None:
    del plugins
    collision, tempered = stepped(page, {"type": COLLISION_TAG})
    _, plain = stepped(page, {"type": "BGK"})

    assert type(collision).__name__ == "TemperedBGK"
    assert type(collision.stabilizer).__name__ == "NumericBGK"
    torch.testing.assert_close(
        tempered.observables["velocity"], plain.observables["velocity"]
    )


def test_the_plugin_configs_refuse_what_the_page_says_they_refuse(
    plugins: dict[str, dict[str, object]],
) -> None:
    method = cast(
        Callable[..., object], plugins[METHOD_TAG]["EntropicFixedScaleCollision"]
    )
    with pytest.raises(ValidationError):
        method(scale=0.0)
    for block in (
        {"type": "BGK", "method": METHOD_TAG, "scale": SCALE},
        {"type": COLLISION_TAG, "method": METHOD_TAG, "scale": SCALE},
        {"type": COLLISION_TAG, "method": "newton", "input_dists": ["F", "Feq"]},
    ):
        with pytest.raises(ValueError, match=repr(block["method"])):
            COLLISION_CONFIGS.validate(block)


def test_the_decorator_refuses_what_the_page_says_it_refuses(
    plugins: dict[str, dict[str, object]],
) -> None:
    class NotACollision: ...

    class Other(BaseCollision[Any]): ...

    with pytest.raises(TypeError, match="must be a subclass of BaseCollision"):
        register_collision("not_a_collision_for_test")(NotACollision)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="Duplicate collision registration"):
        register_collision(COLLISION_TAG)(Other)

    assert ("not_a_collision_for_test", None) not in COLLISION_REGISTRY
    assert plugins


def test_the_plugins_leave_no_trace_once_they_are_taken_away() -> None:
    with registered_plugins():
        assert COLLISION_KEY in COLLISION_CONFIGS.models
        assert METHOD_KEY in COLLISION_CONFIGS.models

    for key in (COLLISION_KEY, METHOD_KEY):
        assert key not in COLLISION_CONFIGS.models
        assert key not in COLLISION_REGISTRY
        assert key not in list_collision_types()


FRESH_REGISTRIES = """
import json
import sys

import neurde

before = "neurde.solver.lbm.collisions" in sys.modules

from neurde.api.collisions import list_collision_types

print(json.dumps([before, list_collision_types()]))
"""


def test_the_import_of_the_module_fills_the_class_registry_before_any_build() -> None:
    done = subprocess.run(
        [sys.executable, "-c", FRESH_REGISTRIES],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO_ROOT,
    )
    before, pairs = json.loads(done.stdout.splitlines()[-1])

    assert before is False
    assert [tuple(pair) for pair in pairs] == sorted(
        NUMERIC + LEARNED, key=lambda key: (key[0], key[1] or "")
    )


def test_the_class_registry_holds_a_class_for_every_config_pair(
    page: dict[str, object],
) -> None:
    del page

    assert set(COLLISION_CONFIGS.models) == set(COLLISION_REGISTRY)
    assert set(NUMERIC + LEARNED) == set(COLLISION_REGISTRY)
    for key in (("BGK", None), ("MRT", None)):
        assert issubclass(COLLISION_REGISTRY[key], BaseCollision)
    for key in NUMERIC + LEARNED[:-1]:
        if key[1] is not None:
            assert issubclass(COLLISION_REGISTRY[key], BaseStabilizer)


def test_a_pair_with_a_config_model_and_no_class_fails_when_the_solver_builds(
    page: dict[str, object],
) -> None:
    namespace: dict[str, object] = {
        "CollisionConfigBase": CollisionConfigBase,
        "NumericCollision": NumericCollision,
    }
    source = (
        "from typing import Literal\n"
        "class OrphanCollision(CollisionConfigBase, NumericCollision):\n"
        "    type: Literal['orphan_for_test'] = 'orphan_for_test'\n"
    )
    exec(compile(source, "orphan", "exec", dont_inherit=True), namespace)  # noqa: S102
    try:
        COLLISION_CONFIGS.register(
            cast(type[CollisionConfigBase], namespace["OrphanCollision"])
        )
        with pytest.raises(
            ValueError,
            match=r"Unknown collision \(type, method\) \('orphan_for_test', None\)",
        ) as caught:
            stepped(page, {"type": "orphan_for_test"})
        assert "(BGK, None)" in str(caught.value)
        assert "`plugins:`" in str(caught.value)
    finally:
        if ("orphan_for_test", None) in COLLISION_CONFIGS.models:
            COLLISION_CONFIGS.unregister(("orphan_for_test", None))
