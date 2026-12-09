# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""A method and a renormalization that a project adds to the learned equilibrium: the
config models and classes register as the built-in ones do, and a case names them by
``type`` and by name."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

import pytest
import torch
from neurde.config.components.learned_closure import (
    METHOD_CONFIGS,
    LearnedClosure,
    MethodConfigBase,
)
from neurde.config.plugins import ensure_package_plugins
from neurde.equilibrium_closures.learned.equilibrium import LearnedEquilibrium
from neurde.equilibrium_closures.learned.method import EquilibriumMethod
from neurde.equilibrium_closures.learned.registry import (
    METHOD_REGISTRY,
    register_equilibrium_method,
)
from neurde.equilibrium_closures.learned.renormalization import (
    RENORMALIZATION_REGISTRY,
    EquilibriumRenormalization,
    get_equilibrium_renormalization,
    register_equilibrium_renormalization,
)
from neurde.equilibrium_closures.learned.vector_renormalization import (
    VECTOR_RENORMALIZATION_REGISTRY,
    VectorEquilibriumRenormalization,
    get_vector_equilibrium_renormalization,
    register_vector_equilibrium_renormalization,
)
from neurde.fields import Fields
from tests.support.solvers import learned_equilibrium_for

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric

TAG = "scaled_for_test"
COMPRESSIBLE = "testing/minimal_compressible"
SCALED = (
    "~model.equilibrium_closure.G.method",
    f"+model.equilibrium_closure.G.method={{type: {TAG}, factor: 3.0}}",
    f"model.equilibrium_closure.G.renormalization={TAG}",
)


class ScaledMethodConfig(MethodConfigBase):
    """The block of a method that a project adds: the mean feature times a factor."""

    type: Literal["scaled_for_test"] = "scaled_for_test"
    factor: float


class ScaledMethod(EquilibriumMethod[ScaledMethodConfig]):
    def __init__(
        self,
        model_config: ScaledMethodConfig,
        n_dims: int,
        *,
        numeric: Numeric,
        input_feature_channels: int | None = None,
    ) -> None:
        super().__init__()
        del n_dims, input_feature_channels
        self.model_config = model_config
        self.scale = torch.nn.Parameter(numeric.tensor(model_config.factor).reshape(()))

    def forward(
        self, features: torch.Tensor, lattice: torch.Tensor, n_dims: int
    ) -> torch.Tensor:
        del n_dims
        links = lattice.norm(dim=1).reshape(1, -1, *([1] * (features.ndim - 2)))
        return self.scale * features.mean(dim=1, keepdim=True) * links


class ScaledExponential(EquilibriumRenormalization):
    def forward(
        self, raw_output: torch.Tensor, variables: Mapping[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del variables
        return torch.exp(raw_output), {}


class ScaledVectorIdentity(VectorEquilibriumRenormalization):
    def forward(
        self, raw_output: torch.Tensor, variables: Mapping[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del variables
        return 2.0 * raw_output, {}


@pytest.fixture
def scaled_method() -> Any:
    """Register the project's method and renormalizations for one test, then remove."""
    METHOD_CONFIGS.register(ScaledMethodConfig)
    register_equilibrium_method(TAG)(ScaledMethod)
    register_equilibrium_renormalization(TAG)(ScaledExponential)
    register_vector_equilibrium_renormalization(TAG)(ScaledVectorIdentity)
    yield
    del METHOD_CONFIGS.models[TAG]
    del METHOD_REGISTRY[TAG]
    del RENORMALIZATION_REGISTRY[TAG]
    del VECTOR_RENORMALIZATION_REGISTRY[TAG]


@pytest.mark.usefixtures("scaled_method")
def test_a_method_that_a_project_registers_is_what_a_closure_config_names() -> None:
    config = LearnedClosure.model_validate(
        {
            "type": "learned_equilibrium",
            "method": {"type": TAG, "factor": 3.0},
            "renormalization": TAG,
            "input_observables": ["density"],
        }
    )

    assert isinstance(config.method, ScaledMethodConfig)
    assert config.method.factor == 3.0
    assert '"factor":3.0' in config.model_dump_json()


@pytest.mark.usefixtures("scaled_method")
def test_a_method_that_a_project_registers_is_what_a_case_runs() -> None:
    model = learned_equilibrium_for(COMPRESSIBLE, *SCALED, population="G")
    density = torch.full((1, 1, 4, 4), 1.1, dtype=torch.float64)
    observables = {
        "density": density,
        "velocity": torch.zeros(1, 2, 4, 4, dtype=torch.float64),
        "temperature": torch.full_like(density, 1.0 / 3.0),
    }
    fields = Fields.build(
        catalog=None,
        dists={},
        mesoscopic={},
        observables=observables,
        units="lattice",
        normalization_type="none",
    )

    model(fields)

    features = torch.concatenate(
        [observables[name] for name in model.input_spec.input_observables], dim=1
    )
    raw = model.method(features, model.lattice.velocities, model.context.grid.D)
    assert isinstance(model, LearnedEquilibrium)
    assert isinstance(model.method, ScaledMethod)
    torch.testing.assert_close(fields.dists["Geq"], torch.exp(raw))


@pytest.mark.usefixtures("scaled_method")
def test_a_renormalization_that_a_project_registers_is_found_by_name() -> None:
    assert get_equilibrium_renormalization(TAG) is ScaledExponential
    assert get_vector_equilibrium_renormalization(TAG) is ScaledVectorIdentity


def test_an_unknown_renormalization_is_refused_with_the_registered_names() -> None:
    with pytest.raises(ValueError, match="identity"):
        get_vector_equilibrium_renormalization("no_such_renormalization")
    with pytest.raises(ValueError, match="exponential"):
        get_equilibrium_renormalization("no_such_renormalization")


def test_a_method_config_and_its_class_answer_to_the_same_tags() -> None:
    ensure_package_plugins("neurde.equilibrium_closures")

    assert set(METHOD_CONFIGS.models) == set(METHOD_REGISTRY)
