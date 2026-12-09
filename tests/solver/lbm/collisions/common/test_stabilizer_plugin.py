# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""A stabilizer that a project registers is what a case and a model name."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Literal

import pytest
import torch
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.model import ModelConfig
from neurde.config.components.stabilizer import (
    NUMERIC_STABILIZER_CONFIGS,
    STABILIZER_CONFIGS,
    NumericStabilizer,
    StabilizerConfigBase,
)
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.solver.lbm.collisions import get_stabilizer
from neurde.solver.lbm.collisions.common.base_stabilizer import BaseStabilizer
from neurde.solver.lbm.collisions.common.stabilizer_registry import (
    STABILIZER_REGISTRY,
    register_stabilizer,
)
from tests.support.assertions import narrow
from tests.support.cases import compose_case
from tests.support.contexts import case_context
from tests.support.fields import lattice_carrier

TAG = "fixed_scale_for_test"
MARKED_TAG = "marked_scale_for_test"


class FixedScaleConfig(StabilizerConfigBase):
    """The block of a stabilizer that a project adds: one scale everywhere."""

    type: Literal["fixed_scale_for_test"] = "fixed_scale_for_test"
    scale: float


class MarkedScaleConfig(StabilizerConfigBase, NumericStabilizer):
    """The block of a project's numeric stabilizer, which a collision may take."""

    type: Literal["marked_scale_for_test"] = "marked_scale_for_test"


class FixedScale(BaseStabilizer[FixedScaleConfig]):
    """Write the configured scale in every cell."""

    def stabilize(
        self, fields: Fields, *, features: torch.Tensor | None, mask: torch.Tensor
    ) -> None:
        del features, mask
        reference = fields.dists["F"]
        fields.mesoscopic["stability_scale"] = torch.full_like(
            reference[:, :1], self.model_config.scale
        )


@pytest.fixture
def fixed_scale() -> Iterator[None]:
    """Register the project's stabilizers for one test and take them away."""
    STABILIZER_CONFIGS.register(FixedScaleConfig)
    STABILIZER_CONFIGS.register(MarkedScaleConfig)
    register_stabilizer(TAG)(FixedScale)
    yield
    del STABILIZER_CONFIGS.models[TAG]
    del STABILIZER_CONFIGS.models[MARKED_TAG]
    del STABILIZER_REGISTRY[TAG]


@pytest.mark.usefixtures("fixed_scale")
def test_a_stabilizer_model_that_a_project_registers_is_what_a_model_names() -> None:
    model = ModelConfig.model_validate({"stabilizer": {"type": TAG, "scale": 1.5}})

    stabilizer = narrow(model.stabilizer, FixedScaleConfig)
    assert stabilizer.scale == 1.5
    assert '"scale":1.5' in model.model_dump_json()


@pytest.mark.usefixtures("fixed_scale")
def test_a_stabilizer_model_that_a_project_registers_writes_its_scale() -> None:
    config = FixedScaleConfig(scale=1.5)

    model = get_stabilizer(
        config,
        LatticeConfig(type="D2Q9"),
        logger=NeurdeProcessLog.null("tests.stabilizer_plugin"),
        context=case_context(compose_case("testing/minimal")),
    )
    fields = lattice_carrier({}, {"F": torch.ones(1, 9, 3, 3, dtype=torch.float64)})
    model.stabilize(fields, features=None, mask=model.filter(fields))

    torch.testing.assert_close(
        fields.mesoscopic["stability_scale"],
        torch.full((1, 1, 3, 3), 1.5, dtype=torch.float64),
    )


@pytest.mark.usefixtures("fixed_scale")
def test_a_numeric_stabilizer_is_one_that_extends_the_marker() -> None:
    marked = NUMERIC_STABILIZER_CONFIGS.validate({"type": MARKED_TAG})

    assert isinstance(marked, MarkedScaleConfig)
    with pytest.raises(ValueError, match="is not one that this block takes"):
        NUMERIC_STABILIZER_CONFIGS.validate({"type": TAG, "scale": 1.5})
