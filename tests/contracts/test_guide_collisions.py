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
    NUMERIC_STABILIZER_CONFIGS,
    STABILIZER_CONFIGS,
    STABILIZER_REGISTRY,
    BaseCollision,
    BaseStabilizer,
    CollisionConfigBase,
    NumericStabilizer,
    StabilizerConfigBase,
    list_collision_types,
    list_stabilizer_types,
    register_collision,
    register_stabilizer,
)
from neurde.api.core import Fields
from pydantic import ValidationError
from tests.contracts.suite_scan import REPO_ROOT
from tests.contracts.test_tutorial_cells import API_GUIDES, run_cells
from tests.support.assertions import narrow

PAGE = API_GUIDES / "collisions.qmd"
COLLISION_TAG = "tempered_bgk"
STABILIZER_TAG = "fixed_scale"
SCALE = 1.5
CELLS = 16 * 16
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
        for tag in (COLLISION_TAG, STABILIZER_TAG):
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
        for configs, tag in (
            (COLLISION_CONFIGS, COLLISION_TAG),
            (STABILIZER_CONFIGS, STABILIZER_TAG),
        ):
            if tag in configs.models:
                configs.unregister(tag)
        COLLISION_REGISTRY.pop(COLLISION_TAG, None)
        STABILIZER_REGISTRY.pop(STABILIZER_TAG, None)


@pytest.fixture(scope="module")
def page() -> dict[str, object]:
    """The namespace that the cells of the page leave."""
    return run_cells(PAGE.read_text(), PAGE.stem)


@pytest.fixture
def plugins() -> Iterator[dict[str, dict[str, object]]]:
    """The plugins of the page, registered for one test."""
    with registered_plugins() as namespaces:
        yield namespaces


def mapping(**stabilizer: object) -> dict[str, object]:
    """The block of the plugin collision, with the stabilizer *stabilizer* if given."""
    block: dict[str, object] = {"type": COLLISION_TAG}
    if stabilizer:
        block["stabilizer"] = {"type": STABILIZER_TAG, **stabilizer}
    return block


def stepped(page: dict[str, object], collision: object) -> tuple[Any, Fields]:
    """The collision that the solver built, and the fields after the page's run."""
    return cast(StepCollision, page["step_collision"])(collision)


def test_the_registries_hold_the_tags_that_the_page_lists(
    page: dict[str, object],
) -> None:
    learned, numeric = list_stabilizer_types()

    assert list_collision_types() == ["BGK", "KBC", "MRT", "entropic_BGK"]
    assert page["learned_classes"] == learned
    assert page["numeric_classes"] == numeric
    assert numeric == ["bgk", "entropic", "entropy_limiter", "kbc", "piecewise"]
    assert len(learned) == 9
    assert sorted(COLLISION_CONFIGS.models) == ["BGK", "KBC", "MRT", "entropic_BGK"]
    assert sorted(NUMERIC_STABILIZER_CONFIGS.models) == [
        "entropic",
        "entropy_limiter",
        "kbc",
        "piecewise",
    ]
    assert page["learned"] == [
        "bgk",
        "cnn",
        "deq",
        "entropy_root_deq",
        "mlp",
        "native_deq",
        "paper_entropy_root_deq",
        "swin",
        "unet",
        "vit",
    ]


def test_the_blocks_of_the_page_validate_into_the_model_that_their_type_selects(
    page: dict[str, object],
) -> None:
    mrt = page["mrt"]
    kbc = page["kbc"]

    assert type(mrt).__name__ == "MRTCollision"
    assert getattr(mrt, "sigma") == 0.98  # noqa: B009
    assert type(getattr(kbc, "stabilizer")).__name__ == "KBCStabilizerConfig"  # noqa: B009
    assert getattr(page["entropic"], "max_iterations") == 20  # noqa: B009
    assert getattr(page["entropic"], "tol") is None  # noqa: B009


def test_the_refusals_of_the_page_are_the_ones_it_prints(
    page: dict[str, object],
) -> None:
    refusals = cast(dict[str, Callable[[], object]], page["refusals"])
    messages: dict[str, str] = {}
    for name, build in refusals.items():
        with pytest.raises(ValidationError) as caught:
            build()
        messages[name] = caught.value.errors()[0]["msg"]

    assert "discards a stabilizer ('entropic')" in messages["a stabilizer on BGK"]
    assert "computes the scale of another collision" in messages["the wrong stabilizer"]
    assert "is not one that this block takes" in messages["a learned stabilizer"]
    assert "set basis: central_hermite" in messages["sigma off the central basis"]
    assert "MRT rates must lie in (0, 2)" in messages["a rate outside (0, 2)"]
    assert messages["a key BGK does not read"] == "Extra inputs are not permitted"


def test_each_collision_of_the_page_runs_with_the_stabilizer_that_the_page_names(
    page: dict[str, object],
) -> None:
    runs = cast(dict[str, tuple[BaseCollision[Any], Fields]], page["runs"])
    expected = {
        "BGK": ("BGK", "NumericBGK", "all", False),
        "entropic_BGK": ("EntropicBGK", "EntropicNewtonRaphson", "all", True),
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


def test_a_collision_with_no_stabilizer_relaxes_at_the_scale_of_plain_bgk(
    page: dict[str, object],
) -> None:
    runs = cast(dict[str, tuple[BaseCollision[Any], Fields]], page["runs"])

    assert float(cast(float, page["gap"])) == 0.0
    assert "stability_scale" not in runs["BGK"][1].mesoscopic


def test_the_plugin_blocks_register_each_tag_in_both_registries(
    plugins: dict[str, dict[str, object]],
) -> None:
    collision_config = narrow(plugins[COLLISION_TAG]["TemperedBGKCollision"], type)
    stabilizer_config = narrow(
        plugins[STABILIZER_TAG]["FixedScaleStabilizerConfig"], type
    )

    assert COLLISION_CONFIGS.models[COLLISION_TAG] is collision_config
    assert issubclass(collision_config, CollisionConfigBase)
    assert COLLISION_REGISTRY[COLLISION_TAG] is plugins[COLLISION_TAG]["TemperedBGK"]
    assert STABILIZER_CONFIGS.models[STABILIZER_TAG] is stabilizer_config
    assert issubclass(stabilizer_config, StabilizerConfigBase)
    assert issubclass(stabilizer_config, NumericStabilizer)
    assert STABILIZER_REGISTRY[STABILIZER_TAG] is plugins[STABILIZER_TAG]["FixedScale"]
    assert STABILIZER_TAG in NUMERIC_STABILIZER_CONFIGS.models
    assert COLLISION_TAG in list_collision_types()
    assert STABILIZER_TAG in list_stabilizer_types()[1]
    assert STABILIZER_TAG not in list_stabilizer_types()[0]
    assert collision_config.STABILIZERS_TAKEN == frozenset({STABILIZER_TAG})


def test_the_plugin_collision_relaxes_with_the_scale_that_its_stabilizer_writes(
    page: dict[str, object], plugins: dict[str, dict[str, object]]
) -> None:
    del plugins
    collision, fields = stepped(page, mapping(scale=SCALE))
    time_scale = fields.mesoscopic["time_scale"]
    applied = fields.mesoscopic["momentum_time_scale"]

    assert type(collision).__name__ == "TemperedBGK"
    assert type(collision.stabilizer).__name__ == "FixedScale"
    scale = fields.mesoscopic["stability_scale"]
    assert (scale.shape[:2], scale.shape[-2:]) == ((1, 1), (16, 16))
    assert bool((scale == SCALE).all())
    torch.testing.assert_close(applied, (time_scale * 2.0 / SCALE).expand_as(applied))
    assert float(applied.mean()) == pytest.approx(
        float(time_scale.mean()) * 4.0 / 3.0, rel=1e-12
    )


def test_the_plugin_collision_with_no_stabilizer_is_plain_bgk(
    page: dict[str, object], plugins: dict[str, dict[str, object]]
) -> None:
    del plugins
    collision, tempered = stepped(page, mapping())
    _, plain = stepped(page, {"type": "BGK"})

    assert type(collision).__name__ == "TemperedBGK"
    assert type(collision.stabilizer).__name__ == "NumericBGK"
    torch.testing.assert_close(
        tempered.observables["velocity"], plain.observables["velocity"]
    )


def test_a_case_that_the_page_names_builds_from_the_mapping_of_the_page(
    plugins: dict[str, dict[str, object]],
) -> None:
    config = COLLISION_CONFIGS.validate(mapping(scale=SCALE))
    stabilizer = narrow(config.stabilizer, StabilizerConfigBase)

    assert type(config) is plugins[COLLISION_TAG]["TemperedBGKCollision"]
    assert config.type == COLLISION_TAG
    assert getattr(stabilizer, "scale") == SCALE  # noqa: B009


def test_the_plugin_configs_refuse_what_the_page_says_they_refuse(
    plugins: dict[str, dict[str, object]],
) -> None:
    stabilizer = cast(
        Callable[..., object], plugins[STABILIZER_TAG]["FixedScaleStabilizerConfig"]
    )
    tempered = cast(
        Callable[..., object], plugins[COLLISION_TAG]["TemperedBGKCollision"]
    )
    with pytest.raises(ValidationError):
        stabilizer(scale=0.0)
    with pytest.raises(ValidationError, match="discards a stabilizer"):
        COLLISION_CONFIGS.validate(
            {"type": "BGK", "stabilizer": {"type": STABILIZER_TAG, "scale": SCALE}}
        )
    with pytest.raises(ValidationError, match="takes its stabilizer from"):
        tempered(stabilizer={"type": "entropic", "input_dists": ["F", "Feq"]})


def test_the_decorators_refuse_what_the_page_says_they_refuse(
    plugins: dict[str, dict[str, object]],
) -> None:
    class NotACollision: ...

    class Other(BaseCollision[Any]): ...

    class OtherStabilizer(BaseStabilizer[Any]): ...

    with pytest.raises(TypeError, match="must be a subclass of BaseCollision"):
        register_collision("not_a_collision_for_test")(NotACollision)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="Duplicate collision registration"):
        register_collision(COLLISION_TAG)(Other)
    with pytest.raises(TypeError, match="must be a subclass of stabilizer"):
        register_stabilizer("not_a_stabilizer_for_test")(NotACollision)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="Duplicate stabilizer registration"):
        register_stabilizer(STABILIZER_TAG)(OtherStabilizer)

    assert "not_a_collision_for_test" not in COLLISION_REGISTRY
    assert "not_a_stabilizer_for_test" not in STABILIZER_REGISTRY
    assert plugins


def test_the_plugins_leave_no_trace_once_they_are_taken_away() -> None:
    with registered_plugins():
        assert COLLISION_TAG in COLLISION_CONFIGS.models
        assert STABILIZER_TAG in STABILIZER_CONFIGS.models

    assert COLLISION_TAG not in COLLISION_CONFIGS.models
    assert COLLISION_TAG not in COLLISION_REGISTRY
    assert STABILIZER_TAG not in STABILIZER_CONFIGS.models
    assert STABILIZER_TAG not in STABILIZER_REGISTRY
    assert STABILIZER_TAG not in NUMERIC_STABILIZER_CONFIGS.models
    assert COLLISION_TAG not in list_collision_types()
    assert STABILIZER_TAG not in {
        tag for tags in list_stabilizer_types() for tag in tags
    }


FRESH_REGISTRIES = """
import json
import sys

import neurde

before = "neurde.solver.lbm.collisions" in sys.modules

from neurde.api.collisions import list_collision_types, list_stabilizer_types

learned, numeric = list_stabilizer_types()
print(json.dumps([before, list_collision_types(), learned + numeric]))
"""


def test_the_import_of_the_module_fills_the_class_registries_before_any_build() -> None:
    done = subprocess.run(
        [sys.executable, "-c", FRESH_REGISTRIES],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO_ROOT,
    )
    before, collisions, stabilities = json.loads(done.stdout.splitlines()[-1])

    assert before is False
    assert collisions == ["BGK", "KBC", "MRT", "entropic_BGK"]
    assert {"bgk", "entropic", "kbc", "mlp", "vit"} <= set(stabilities)


def test_the_class_registries_hold_a_class_for_every_config_tag(
    page: dict[str, object],
) -> None:
    del page

    assert set(COLLISION_CONFIGS.models) == set(COLLISION_REGISTRY)
    assert set(STABILIZER_CONFIGS.models) == set(STABILIZER_REGISTRY)
    assert {"BGK", "KBC", "MRT", "entropic_BGK"} == set(COLLISION_REGISTRY)
    assert {"bgk", "entropic", "kbc", "mlp", "vit"} <= set(STABILIZER_REGISTRY)
    assert all(issubclass(cls, BaseCollision) for cls in COLLISION_REGISTRY.values())
    assert all(issubclass(cls, BaseStabilizer) for cls in STABILIZER_REGISTRY.values())


def test_a_tag_with_a_config_model_and_no_class_fails_when_the_solver_builds(
    page: dict[str, object],
) -> None:
    namespace: dict[str, object] = {"CollisionConfigBase": CollisionConfigBase}
    source = (
        "from typing import Literal\n"
        "class OrphanCollision(CollisionConfigBase):\n"
        "    type: Literal['orphan_for_test'] = 'orphan_for_test'\n"
    )
    exec(compile(source, "orphan", "exec", dont_inherit=True), namespace)  # noqa: S102
    try:
        COLLISION_CONFIGS.register(
            cast(type[CollisionConfigBase], namespace["OrphanCollision"])
        )
        with pytest.raises(
            ValueError, match="Unknown collision type 'orphan_for_test'"
        ) as caught:
            stepped(page, {"type": "orphan_for_test"})
        assert "the registered ones are ['BGK', 'KBC', 'MRT'" in str(caught.value)
        assert "`plugins:`" in str(caught.value)
    finally:
        if "orphan_for_test" in COLLISION_CONFIGS.models:
            COLLISION_CONFIGS.unregister("orphan_for_test")
