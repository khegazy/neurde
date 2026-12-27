# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""A realization of the entropic collision that a project registers is what a case and
a model name."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Literal

import pytest
import torch
from neurde.config.collisions.common.base_collision import (
    COLLISION_CONFIGS,
    NumericCollision,
)
from neurde.config.collisions.entropic.entropic import EntropicBGKCollision
from neurde.config.components.model import ModelConfig
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.solver.lbm.collisions import get_collision
from neurde.solver.lbm.collisions.common.collision_registry import (
    COLLISION_REGISTRY,
    register_collision,
)
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK
from tests.support.assertions import narrow
from tests.support.cases import compose_case
from tests.support.contexts import case_context
from tests.support.fields import lattice_carrier

TAG = "fixed_scale_for_test"
MARKED_TAG = "marked_scale_for_test"


class FixedScaleConfig(EntropicBGKCollision):
    """The block of an entropic method that a project adds: one scale everywhere."""

    method: Literal["fixed_scale_for_test"] = "fixed_scale_for_test"
    scale: float


class MarkedScaleConfig(EntropicBGKCollision, NumericCollision):
    """The block of a project's numeric entropic method, which a case may take."""

    method: Literal["marked_scale_for_test"] = "marked_scale_for_test"


class FixedScale(EntropicBGK[FixedScaleConfig]):
    """Write the configured scale in every cell."""

    def entropic_scale(
        self,
        fields: Fields,
        *,
        features: torch.Tensor | None,
        cells: torch.Tensor | None,
    ) -> None:
        del features, cells
        reference = fields.dists["F"]
        fields.mesoscopic["entropic_scale"] = torch.full_like(
            reference[:, :1], self.config.scale
        )


@pytest.fixture
def fixed_scale() -> Iterator[None]:
    """Register the project's methods for one test and take them away."""
    COLLISION_CONFIGS.register(FixedScaleConfig)
    COLLISION_CONFIGS.register(MarkedScaleConfig)
    register_collision("entropic", method=TAG)(FixedScale)
    yield
    COLLISION_CONFIGS.unregister(("entropic", TAG))
    COLLISION_CONFIGS.unregister(("entropic", MARKED_TAG))
    del COLLISION_REGISTRY["entropic", TAG]


@pytest.mark.usefixtures("fixed_scale")
def test_a_method_that_a_project_registers_is_what_a_model_names() -> None:
    model = ModelConfig.model_validate(
        {"collision": {"type": "entropic", "method": TAG, "scale": 1.5}}
    )

    collision = narrow(model.collision, FixedScaleConfig)
    assert collision.scale == 1.5
    assert '"scale":1.5' in model.model_dump_json()


@pytest.mark.usefixtures("fixed_scale")
def test_a_method_that_a_project_registers_writes_its_scale() -> None:
    config = FixedScaleConfig(scale=1.5)

    model = narrow(
        get_collision(
            config,
            logger=NeurdeProcessLog.null("tests.realization_plugin"),
            context=case_context(compose_case("testing/minimal")),
        ),
        FixedScale,
    )
    fields = lattice_carrier({}, {"F": torch.ones(1, 9, 3, 3, dtype=torch.float64)})
    model.entropic_scale(fields, features=None, cells=None)

    torch.testing.assert_close(
        fields.mesoscopic["entropic_scale"],
        torch.full((1, 1, 3, 3), 1.5, dtype=torch.float64),
    )


@pytest.mark.usefixtures("fixed_scale")
def test_a_numeric_method_is_one_that_extends_the_marker() -> None:
    numeric = COLLISION_CONFIGS.subset("numeric collision", NumericCollision)
    marked = numeric.validate({"type": "entropic", "method": MARKED_TAG})

    assert isinstance(marked, MarkedScaleConfig)
    with pytest.raises(ValueError, match="is not one that this block takes"):
        numeric.validate({"type": "entropic", "method": TAG, "scale": 1.5})
