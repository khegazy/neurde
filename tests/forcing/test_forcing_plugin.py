# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The forcing-term block is open: a project adds a law by registering a config model
beside the class, and a case names it as it names ``constant``, alone or in a sum."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Literal

import pytest
import torch
from neurde.config.components.forcing import (
    FORCING_CONFIGS,
    LEAF_FORCING_CONFIGS,
    CenteredForcingTermConfig,
    ForcingTermConfigBase,
    LeafForcingTerm,
    MultipoleSourcesForcingTermConfig,
    SumForcingTermConfig,
)
from neurde.config.physics.weakly_compressible_isothermal_fluids import (
    WeaklyCompressiblePhysicsConfig,
)
from neurde.config.plugins import ensure_package_plugins
from neurde.forcing import ForcingLaw, ForcingState, forcing_law_class
from neurde.forcing.laws.constant import ConstantForcing
from neurde.forcing.laws.sum import SumForcing
from neurde.forcing.registry import FORCING_REGISTRY, register_forcing
from pydantic import ValidationError
from tests.support.assertions import narrow, present
from tests.support.forcing import forcing_law, momentum_fields

TAG = "scaled_for_test"
UNCENTERED_TAG = "unleafed_for_test"
GRID = (4, 5)


class ScaledForcingConfig(LeafForcingTerm):
    """The block of a law that a project adds: the density times a constant."""

    type: Literal["scaled_for_test"] = "scaled_for_test"
    factor: float


class ScaledForcing(ForcingLaw[ScaledForcingConfig]):
    def calculate_sources(
        self,
        observables: Mapping[str, torch.Tensor],
        *,
        dt: float | torch.Tensor,
        step: int | torch.Tensor,
        state: ForcingState | None,
    ) -> tuple[dict[str, torch.Tensor], ForcingState | None]:
        del dt, step
        carrier = self.momentum_carrier(observables)
        force = torch.zeros_like(observables["velocity"])
        force[:, 0] = self.config.factor
        return {"momentum": carrier * force}, state


class NotATermConfig(ForcingTermConfigBase):
    """A law that a project adds and that is not a term: it is not a leaf."""

    type: Literal["unleafed_for_test"] = "unleafed_for_test"


@pytest.fixture
def scaled_forcing() -> Iterator[None]:
    """Register the project's law for one test and take it away after."""
    FORCING_CONFIGS.register(ScaledForcingConfig)
    FORCING_CONFIGS.register(NotATermConfig)
    register_forcing(TAG)(ScaledForcing)
    yield
    del FORCING_CONFIGS.models[TAG]
    del FORCING_CONFIGS.models[UNCENTERED_TAG]
    del FORCING_REGISTRY[TAG]


def physics_with(forcing: object) -> WeaklyCompressiblePhysicsConfig:
    return WeaklyCompressiblePhysicsConfig.model_validate(
        {"type": "weakly_compressible_isothermal_fluids", "forcing_term": forcing}
    )


def test_the_config_and_the_class_registries_answer_to_the_same_tags() -> None:
    ensure_package_plugins("neurde.forcing")

    assert set(FORCING_CONFIGS.models) == set(FORCING_REGISTRY)


def test_the_terms_of_a_sum_are_the_models_that_extend_the_leaf_marker() -> None:
    assert set(LEAF_FORCING_CONFIGS.models) == {
        "linear",
        "random_modes",
        "uniform_energy",
        "constant",
        "darcy_forchheimer",
    }
    assert "sum" not in LEAF_FORCING_CONFIGS.models
    assert MultipoleSourcesForcingTermConfig.__name__ not in {
        model.__name__ for model in LEAF_FORCING_CONFIGS.models.values()
    }


@pytest.mark.usefixtures("scaled_forcing")
def test_a_law_that_a_project_registers_is_what_a_case_names() -> None:
    physics = physics_with({"type": TAG, "factor": 3.0})

    forcing = narrow(present(physics.forcing_term), ScaledForcingConfig)
    assert forcing.factor == 3.0
    assert '"factor":3.0' in physics.model_dump_json()
    assert forcing_law_class(TAG) is ScaledForcing


@pytest.mark.usefixtures("scaled_forcing")
def test_a_law_that_a_project_registers_is_built_and_adds_its_force() -> None:
    law = forcing_law(f"{{type: {TAG}, factor: 3.0}}", grid=GRID, kind=ScaledForcing)
    fields = momentum_fields(GRID)

    sources, state = law.calculate_sources(fields, dt=1.0, step=0, state=None)

    expected = torch.zeros_like(fields["velocity"])
    expected[:, 0] = 3.0
    torch.testing.assert_close(sources["momentum"], fields["density"] * expected)
    assert state is None


@pytest.mark.usefixtures("scaled_forcing")
def test_a_law_that_a_project_registers_is_a_term_of_a_sum() -> None:
    law = forcing_law(
        f"{{type: sum, terms: [{{type: {TAG}, factor: 3.0}}, "
        "{type: constant, force: [1.0, 0.0]}]}",
        grid=GRID,
        kind=SumForcing,
    )

    assert [type(term) for term in law.laws] == [ScaledForcing, ConstantForcing]


@pytest.mark.usefixtures("scaled_forcing")
def test_a_term_of_a_sum_states_no_force_centering_whoever_adds_it() -> None:
    term = {"type": TAG, "factor": 3.0, "force_centering": "explicit"}

    with pytest.raises(ValidationError, match="a sum states it, not a term"):
        SumForcingTermConfig.model_validate(
            {"type": "sum", "terms": [term, {"type": "constant", "force": [1.0]}]}
        )

    states_it = SumForcingTermConfig.model_validate(
        {
            "type": "sum",
            "terms": [
                {"type": TAG, "factor": 3.0},
                {"type": "constant", "force": [1.0]},
            ],
            "force_centering": "explicit",
        }
    )
    assert isinstance(states_it, CenteredForcingTermConfig)
    assert states_it.force_centering == "explicit"


@pytest.mark.usefixtures("scaled_forcing")
def test_a_law_that_is_not_a_leaf_is_a_block_and_not_a_term() -> None:
    assert isinstance(
        physics_with({"type": UNCENTERED_TAG}).forcing_term, NotATermConfig
    )

    with pytest.raises(ValidationError, match="not one that this block takes"):
        SumForcingTermConfig.model_validate(
            {
                "type": "sum",
                "terms": [
                    {"type": "constant", "force": [1.0]},
                    {"type": UNCENTERED_TAG},
                ],
            }
        )


def test_a_tag_that_no_law_answers_to_is_refused_with_the_known_ones() -> None:
    with pytest.raises(ValidationError, match="unknown forcing term type 'nope'"):
        physics_with({"type": "nope"})
