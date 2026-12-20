# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The page ``docs/api/closures.qmd`` says what its cells and its plugins do.

The cells run as in ``test_tutorial_cells``. The two plugin recipes of the page are static
blocks, so the test takes each block out of the page text and runs it, with the clean-up
that a plugin test needs: a plugin left in the registries would stay for the rest of the
session. The test reads every registry through ``neurde.api.closures``. The class registries
are dicts, so ``pop`` removes a tag. A ``Variants`` has no remove method, so the clean-up
pops the tag from its ``.models``.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from typing import Any, Literal, cast

import pytest
import torch
from neurde.api.closures import (
    CLOSURE_CONFIGS,
    EQUILIBRIUM_REGISTRY,
    METHOD_CONFIGS,
    METHOD_REGISTRY,
    RENORMALIZATION_REGISTRY,
    VECTOR_RENORMALIZATION_REGISTRY,
    BaseEquilibrium,
    ClosureConfigBase,
    EquilibriumMethod,
    EquilibriumRenormalization,
    GradClosure,
    LearnedClosure,
    LevermoreClosure,
    LevermoreIsothermalClosure,
    MLPMethodConfig,
    VectorEquilibriumRenormalization,
    register_equilibrium,
    register_vector_equilibrium_renormalization,
)
from neurde.api.core import Fields
from neurde.equilibrium_closures.learned.equilibrium import LearnedEquilibrium
from pydantic import ValidationError
from tests.contracts.suite_scan import REPO_ROOT
from tests.contracts.test_tutorial_cells import API_GUIDES, run_cells
from tests.support.assertions import narrow

PAGE = API_GUIDES / "closures.qmd"
CLOSURE_TAG = "first_order"
METHOD_TAG = "link_norm"
RENORMALIZATION_TAG = "soft_weighted"
BLOCK = r"^```python\n(# plugin: {tag}\n.*?)^```"
TABLE_ROW = re.compile(r"^\| `(\w+)`\s+\| ((?:`\w+`(?:, )?)+|none)\s+\|", re.MULTILINE)
Standalone = Callable[[object], BaseEquilibrium[Any]]
Carrier = Callable[[torch.Tensor, torch.Tensor], Fields]
StepLbm = Callable[..., tuple[BaseEquilibrium[Any], dict[str, torch.Tensor]]]
LEARNED = {
    "type": "learned_equilibrium",
    "renormalization": RENORMALIZATION_TAG,
    "input_observables": ["density"],
    "method": {"type": METHOD_TAG, "gain": 0.5},
}


def plugin_source(tag: str) -> str:
    """The code of the plugin block that carries the comment ``# plugin: tag``."""
    found = re.findall(
        BLOCK.format(tag=tag), PAGE.read_text(), re.DOTALL | re.MULTILINE
    )
    assert len(found) == 1, f"the page holds exactly one plugin block {tag!r}"
    return found[0]


def withdraw() -> None:
    """Take everything that the two plugin blocks register out of the registries."""
    CLOSURE_CONFIGS.models.pop(CLOSURE_TAG, None)
    EQUILIBRIUM_REGISTRY.pop(CLOSURE_TAG, None)
    METHOD_CONFIGS.models.pop(METHOD_TAG, None)
    METHOD_REGISTRY.pop(METHOD_TAG, None)
    RENORMALIZATION_REGISTRY.pop(RENORMALIZATION_TAG, None)


@contextmanager
def registered(*tags: str, edit: tuple[str, str] | None = None) -> Generator[None]:
    """Run the plugin blocks named by *tags*, and withdraw them after."""
    try:
        for tag in tags:
            source = plugin_source(tag)
            if edit is not None:
                assert source.count(edit[0]) == 1, (
                    "the edit meets one line of the block"
                )
                source = source.replace(*edit)
            namespace: dict[str, object] = {"__name__": f"plugin_{tag}"}
            exec(
                compile(source, f"api-closures {tag}", "exec", dont_inherit=True),
                namespace,
            )  # noqa: S102
        yield
    finally:
        withdraw()


@pytest.fixture(scope="module")
def page() -> dict[str, object]:
    """The namespace that the cells of the page leave."""
    return run_cells(PAGE.read_text(), PAGE.stem)


@pytest.fixture
def first_order() -> Iterator[None]:
    """The numeric closure of the page, registered for one test."""
    with registered(CLOSURE_TAG):
        yield


@pytest.fixture
def link_norm() -> Iterator[None]:
    """The learned method and the renormalization of the page, for one test."""
    with registered("method"):
        yield


def state() -> tuple[torch.Tensor, torch.Tensor]:
    """The state of the page's closure cell: density 1.2 and a constant velocity."""
    density = torch.full((1, 1, 4, 4), 1.2, dtype=torch.float64)
    velocity = torch.zeros((1, 2, 4, 4), dtype=torch.float64)
    velocity[:, 0] = 0.03
    velocity[:, 1] = -0.02
    return density, velocity


def populations_of(
    page: dict[str, object], closure: object
) -> tuple[BaseEquilibrium[Any], torch.Tensor, torch.Tensor, torch.Tensor]:
    """The closure of the page, its populations on the state, and the state."""
    built = cast(Standalone, page["standalone"])(closure)
    density, velocity = state()
    fields = cast(Carrier, page["carrier"])(density, velocity)
    built(fields)
    return built, fields.dists[built.equilibrium_key], density, velocity


def momentum_of(built: BaseEquilibrium[Any], populations: torch.Tensor) -> torch.Tensor:
    """The first moment of *populations* on the links of the lattice of *built*."""
    links = built.lattice.velocities.to(populations.dtype)
    return torch.einsum("bq...,qd->bd...", populations, links)


def test_the_tables_name_the_tag_of_each_config_model() -> None:
    rows = TABLE_ROW.findall(PAGE.read_text())
    checked = 0
    for name, tags in rows:
        if tags == "none":
            continue
        registry = (
            CLOSURE_CONFIGS
            if name.endswith("Closure") or name == "LearnedClosure"
            else METHOD_CONFIGS
        )
        for tag in re.findall(r"\w+", tags):
            assert registry.models[tag].__name__ == name
            checked += 1

    assert checked == 22


def test_the_registered_tags_are_the_ones_the_page_prints(
    page: dict[str, object],
) -> None:
    del page

    assert sorted(CLOSURE_CONFIGS.models) == [
        "entropic",
        "extended",
        "flux_energy",
        "flux_energy_glm",
        "flux_field",
        "flux_field_glm",
        "flux_mass",
        "flux_momentum",
        "flux_psi",
        "grad",
        "learned_equilibrium",
        "levermore",
        "levermore_isothermal",
        "mhd_f",
        "mhd_g",
        "polynomial",
    ]
    assert sorted(METHOD_CONFIGS.models) == [
        "cnn_lambda",
        "mhd_g_percomp_coeff",
        "mhd_g_shared_coeff_vec_head",
        "mhd_g_traceless2x2",
        "mlp",
        "vit_lambda",
    ]


def test_the_class_registries_hold_the_tags_of_the_config_registries(
    page: dict[str, object],
) -> None:
    del page

    assert sorted(EQUILIBRIUM_REGISTRY) == sorted(CLOSURE_CONFIGS.models)
    assert sorted(METHOD_REGISTRY) == sorted(METHOD_CONFIGS.models)


FRESH_REGISTRIES = """
import json

from neurde.api.closures import (
    CLOSURE_CONFIGS,
    EQUILIBRIUM_REGISTRY,
    METHOD_CONFIGS,
    METHOD_REGISTRY,
    RENORMALIZATION_REGISTRY,
)

print(
    json.dumps(
        [
            sorted(EQUILIBRIUM_REGISTRY) == sorted(CLOSURE_CONFIGS.models),
            sorted(METHOD_REGISTRY) == sorted(METHOD_CONFIGS.models),
            len(EQUILIBRIUM_REGISTRY),
            len(METHOD_REGISTRY),
            len(RENORMALIZATION_REGISTRY),
        ]
    )
)
"""


def test_the_import_of_the_module_fills_the_class_registries_before_any_build() -> None:
    done = subprocess.run(
        [sys.executable, "-c", FRESH_REGISTRIES],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO_ROOT,
    )

    assert json.loads(done.stdout.splitlines()[-1]) == [True, True, 16, 6, 11]


def test_the_renormalizations_that_ship_are_the_ones_the_page_lists() -> None:
    assert set(RENORMALIZATION_REGISTRY) == {
        "identity",
        "exponential",
        "weighted_exponential",
        "density_exponential",
        "density_weighted_exponential",
        "energy_softmax",
        "energy_softmax_flux_correction",
        "softmax_mass",
        "linear_mass_correction",
        "conservative_projection",
        "softmax_momentum_correction",
    }
    assert set(VECTOR_RENORMALIZATION_REGISTRY) == {"identity"}


def test_the_defaults_of_the_levermore_models_are_the_ones_the_page_states(
    page: dict[str, object],
) -> None:
    levermore = LevermoreClosure()
    isothermal = narrow(page["isothermal"], LevermoreIsothermalClosure)

    for model in (levermore, isothermal):
        assert (model.max_iterations, model.delta_clip) == (50, 2.5)
        assert (model.line_search, model.lambda_clamp) == (8, 1e6)
        assert model.jacobian_reg == 1e-12
    assert (levermore.atol, isothermal.atol) == (1e-6, 1e-12)
    assert (levermore.initial_guess, isothermal.initial_guess) == ("zero", "analytic")


def test_the_refusals_of_the_page_are_the_ones_it_prints(
    page: dict[str, object],
) -> None:
    refusals = cast(dict[str, Callable[[], object]], page["refusals"])
    messages: dict[str, str] = {}
    for name, build in refusals.items():
        with pytest.raises(ValidationError) as caught:
            build()
        messages[name] = caught.value.errors()[0]["msg"]

    assert messages["a field of another closure"] == "Extra inputs are not permitted"
    assert (
        messages["a quantity that grad lacks"] == "Input should be 'mass' or 'energy'"
    )
    assert messages["no renormalization"] == "Field required"
    assert "unknown equilibrium method type 'nope'" in messages["an unknown method"]
    assert messages["an edit of a model"] == "Instance is frozen"
    assert "unknown closure type 'nope'" in messages["an unknown closure in a field"]
    with pytest.raises(ValueError, match="unknown closure type 'nope'"):
        CLOSURE_CONFIGS.validate({"type": "nope"})


def test_the_learned_block_of_the_page_reads_its_method_through_the_registry(
    page: dict[str, object],
) -> None:
    learned = narrow(page["learned"], LearnedClosure)

    assert type(learned.method).__name__ == "MLPMethodConfig"
    assert learned.renormalization == "softmax_mass"
    assert learned.output_layout == "scalar"
    assert learned.reference_equilibrium is None


def test_a_field_of_type_closure_config_or_method_config_keeps_the_selected_model(
    page: dict[str, object],
) -> None:
    held = cast(Any, page["held"])

    assert isinstance(held.closure, GradClosure)
    assert held.closure.role == "energy"
    assert isinstance(held.method, MLPMethodConfig)
    assert '"role":"energy"' in held.model_dump_json()


def test_the_levermore_closure_reproduces_the_mass_and_the_momentum_and_keeps_a_carry(
    page: dict[str, object],
) -> None:
    closure = narrow(page["closure"], BaseEquilibrium)
    carry = closure.warm_start()
    populations = narrow(page["populations"], torch.Tensor)
    density, velocity = state()

    assert closure.cell_local
    assert sorted(closure.reads) == ["density", "velocity"]
    assert closure.equilibrium_key == "Feq"
    assert tuple(populations.shape) == (1, 9, 4, 4)
    assert closure.label == "F"
    mass = populations.sum(dim=1, keepdim=True)
    torch.testing.assert_close(mass, density, rtol=0.0, atol=1e-12)
    torch.testing.assert_close(
        momentum_of(closure, populations), density * velocity, rtol=0.0, atol=1e-12
    )
    assert carry.is_empty(), "the page resets the closure at its end"


def test_a_levermore_run_keeps_three_multipliers_in_each_cell_and_the_mass(
    page: dict[str, object],
) -> None:
    solved = narrow(page["solved"], BaseEquilibrium)
    observables = cast(dict[str, torch.Tensor], page["solved_observables"])
    carry = solved.warm_start()

    assert carry.lambdas is not None
    assert carry.lambdas_converged_mask is not None
    assert tuple(carry.lambdas.shape) == (1, 3, 16, 16)
    assert bool(carry.lambdas_converged_mask.all())
    assert float(observables["density"].mean()) == pytest.approx(1.0, abs=1e-12)
    assert 0.04 < float(observables["velocity"][0, :, -1].abs().max()) < 0.05


def test_the_untrained_learned_closure_returns_the_weights_and_stops_the_flow(
    page: dict[str, object],
) -> None:
    net = narrow(page["net"], LearnedEquilibrium)
    observables = cast(dict[str, torch.Tensor], page["net_observables"])

    assert type(net.method).__name__ == "MLPMethod"
    assert sum(p.numel() for p in net.parameters()) == 200
    assert net.warm_start().is_empty()
    assert float(observables["density"].mean()) == pytest.approx(1.0, abs=1e-12)
    assert float(observables["velocity"][0, :, -1].abs().max()) < 1e-6


def test_the_first_order_block_registers_one_tag_in_both_registries(
    first_order: None,
) -> None:
    config = CLOSURE_CONFIGS.models[CLOSURE_TAG]

    assert config.__name__ == "FirstOrderClosure"
    assert CLOSURE_TAG in EQUILIBRIUM_REGISTRY
    assert issubclass(EQUILIBRIUM_REGISTRY[CLOSURE_TAG], BaseEquilibrium)
    assert EQUILIBRIUM_REGISTRY[CLOSURE_TAG].__name__ == "FirstOrderEquilibrium"


@pytest.mark.parametrize("weight", [1.0, 0.5, 0.0])
def test_the_first_order_populations_sum_to_the_density_and_carry_the_weighted_momentum(
    page: dict[str, object], first_order: None, weight: float
) -> None:
    closure, populations, density, velocity = populations_of(
        page, {"type": CLOSURE_TAG, "momentum_weight": weight}
    )

    assert type(closure).__name__ == "FirstOrderEquilibrium"
    assert closure.cell_local
    torch.testing.assert_close(
        populations.sum(dim=1, keepdim=True), density, rtol=0.0, atol=1e-12
    )
    torch.testing.assert_close(
        momentum_of(closure, populations),
        weight * density * velocity,
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("weight", "low", "high"), [(1.0, 0.04, 0.05), (0.5, 0.0, 1e-3)]
)
def test_the_first_order_closure_steps_a_run_and_a_smaller_weight_removes_momentum(
    page: dict[str, object], first_order: None, weight: float, low: float, high: float
) -> None:
    closure, observables = cast(StepLbm, page["step_lbm"])(
        {"type": CLOSURE_TAG, "momentum_weight": weight}
    )

    assert type(closure).__name__ == "FirstOrderEquilibrium"
    assert float(observables["density"].mean()) == pytest.approx(1.0, abs=1e-12)
    assert low < float(observables["velocity"][0, :, -1].abs().max()) < high


def test_the_first_order_closure_refuses_what_the_page_says_it_refuses(
    page: dict[str, object], first_order: None
) -> None:
    config = cast(Callable[..., object], CLOSURE_CONFIGS.models[CLOSURE_TAG])
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        config(momentum_weight=1.5)
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        config(momentum_weight=-0.1)

    with pytest.raises(ValueError, match="Duplicate equilibrium registration"):
        register_equilibrium(CLOSURE_TAG)(type("Other", (BaseEquilibrium,), {}))
    with pytest.raises(TypeError, match="must be a subclass"):
        register_equilibrium("not_a_closure")(cast(Any, int))
    assert "not_a_closure" not in EQUILIBRIUM_REGISTRY


def test_a_closure_that_reads_what_no_component_declares_is_refused_at_build(
    page: dict[str, object],
) -> None:
    edit = (
        'frozenset({"density", "velocity"})',
        'frozenset({"density", "velocity", "magnetic_field"})',
    )
    with registered(CLOSURE_TAG, edit=edit):
        with pytest.raises(ValueError, match=r"reads \['magnetic_field'\]"):
            cast(StepLbm, page["step_lbm"])({"type": CLOSURE_TAG})


def test_a_closure_tag_with_a_model_and_no_class_fails_when_the_solver_builds(
    page: dict[str, object],
) -> None:
    class OnlyConfig(ClosureConfigBase):
        type: Literal["only_config_for_guide"] = "only_config_for_guide"

    try:
        CLOSURE_CONFIGS.register(OnlyConfig)
        assert "only_config_for_guide" not in EQUILIBRIUM_REGISTRY
        with pytest.raises(
            ValueError, match="Unknown equilibrium type 'only_config_for_guide'"
        ) as caught:
            cast(StepLbm, page["step_lbm"])({"type": "only_config_for_guide"})
        assert "the registered ones are ['entropic'" in str(caught.value)
        assert "`plugins:`" in str(caught.value)
    finally:
        CLOSURE_CONFIGS.models.pop("only_config_for_guide", None)


def test_the_first_order_block_leaves_no_trace_once_it_is_taken_away(
    page: dict[str, object],
) -> None:
    with registered(CLOSURE_TAG):
        assert CLOSURE_TAG in CLOSURE_CONFIGS.models

    assert CLOSURE_TAG not in CLOSURE_CONFIGS.models
    assert CLOSURE_TAG not in EQUILIBRIUM_REGISTRY
    with pytest.raises(ValueError, match="unknown closure type 'first_order'"):
        CLOSURE_CONFIGS.validate({"type": CLOSURE_TAG})
    with pytest.raises(ValidationError):
        cast(Callable[..., object], page["lbm_run"])({"type": CLOSURE_TAG})


def test_the_method_block_registers_the_config_the_class_and_the_renormalization(
    link_norm: None,
) -> None:
    config = METHOD_CONFIGS.models[METHOD_TAG]

    assert config.__name__ == "LinkNormMethodConfig"
    assert issubclass(METHOD_REGISTRY[METHOD_TAG], EquilibriumMethod)
    assert issubclass(
        RENORMALIZATION_REGISTRY[RENORMALIZATION_TAG], EquilibriumRenormalization
    )
    block = LearnedClosure.model_validate(LEARNED)
    assert type(block.method).__name__ == "LinkNormMethodConfig"
    with pytest.raises(ValidationError, match="Field required"):
        LearnedClosure.model_validate({**LEARNED, "method": {"type": METHOD_TAG}})


def test_the_learned_closure_of_the_method_block_is_the_softmax_of_the_scaled_features(
    page: dict[str, object], link_norm: None
) -> None:
    closure, populations, density, _ = populations_of(page, LEARNED)

    learned = narrow(closure, LearnedEquilibrium)
    assert type(learned.method).__name__ == "LinkNormMethod"
    assert [name for name, _ in learned.named_parameters()] == ["method.gain"]
    links = learned.lattice.velocities
    weights = learned.lattice.static_weights
    raw = 0.5 * density * links.norm(dim=1).reshape(1, -1, 1, 1)
    expected = density * torch.softmax(raw + torch.log(weights.reshape(1, -1, 1, 1)), 1)
    torch.testing.assert_close(populations, expected)
    torch.testing.assert_close(
        populations.sum(dim=1, keepdim=True), density, rtol=0.0, atol=1e-12
    )
    assert (
        float((populations - density * weights.reshape(1, -1, 1, 1)).abs().max()) > 1e-3
    )


def test_the_learned_closure_of_the_method_block_steps_a_run_and_keeps_the_mass(
    page: dict[str, object], link_norm: None
) -> None:
    closure, observables = cast(StepLbm, page["step_lbm"])(LEARNED)

    assert type(narrow(closure, LearnedEquilibrium).method).__name__ == "LinkNormMethod"
    assert float(observables["density"].mean()) == pytest.approx(1.0, abs=1e-12)


def test_a_renormalization_nobody_registered_is_refused_when_the_closure_is_built(
    page: dict[str, object], link_norm: None
) -> None:
    unknown = {**LEARNED, "renormalization": "never_registered"}

    with pytest.raises(
        ValueError, match="Unknown equilibrium renormalization"
    ) as caught:
        cast(Standalone, page["standalone"])(unknown)
    assert RENORMALIZATION_TAG in str(caught.value)


def test_a_vector_renormalization_registers_as_the_page_says() -> None:
    class Doubling(VectorEquilibriumRenormalization):
        def forward(
            self, raw_output: torch.Tensor, variables: Any
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            del variables
            return 2.0 * raw_output, {}

    try:
        returned = register_vector_equilibrium_renormalization("doubling_for_guide")(
            Doubling
        )
        assert returned is Doubling
        assert VECTOR_RENORMALIZATION_REGISTRY["doubling_for_guide"] is Doubling
    finally:
        VECTOR_RENORMALIZATION_REGISTRY.pop("doubling_for_guide", None)


def test_the_method_block_leaves_no_trace_once_it_is_taken_away() -> None:
    with registered("method"):
        assert METHOD_TAG in METHOD_CONFIGS.models

    assert METHOD_TAG not in METHOD_CONFIGS.models
    assert METHOD_TAG not in METHOD_REGISTRY
    assert RENORMALIZATION_TAG not in RENORMALIZATION_REGISTRY
    with pytest.raises(ValidationError, match="unknown equilibrium method type"):
        LearnedClosure.model_validate(LEARNED)


def test_every_plugin_block_of_the_page_is_run_by_this_file() -> None:
    blocks = re.findall(
        r"^```python\n# plugin: (\w+)\n", PAGE.read_text(), re.MULTILINE
    )

    assert blocks == [CLOSURE_TAG, "method"]
