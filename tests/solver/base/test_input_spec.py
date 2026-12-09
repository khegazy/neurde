# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.solver.base.input_spec`: the labels a component reads, how many channels they
make and the features built from a carrier."""

from __future__ import annotations

import pytest
import torch
from neurde.calculators import Calculator, ChannelDims
from neurde.config.components.calculators import NeqConfig
from neurde.fields import Fields
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base.input_spec import InputSpec
from tests.support.solvers import fresh_solver_for

N = 4


def spec(*observables: str, dists: tuple[str, ...] = ()) -> InputSpec:
    return InputSpec(
        input_dists=dists,
        input_observables=observables,
        input_observables_all=False,
        input_dist_calculator=None,
        input_variable_calculator=None,
    )


def carrier() -> Fields:
    return Fields.build(
        catalog=None,
        dists={"F": torch.zeros(2, 9, N, N, dtype=torch.float64)},
        observables={"density": torch.ones(2, 1, N, N, dtype=torch.float64)},
    )


def features(input_spec: InputSpec, parameters: dict[str, object]) -> torch.Tensor:
    return input_spec.build_features(
        carrier(),
        solver=kinetic_solver_of(fresh_solver_for("testing/minimal_weakly")),
        parameters=parameters,
        component="learned closure",
    )


def test_the_channels_of_fneq_l2_and_a_vorticity_are_the_calculators() -> None:
    input_spec = InputSpec(
        input_dists=("F", "Fneq_L2"),
        input_observables=("vorticity",),
        input_observables_all=False,
        input_dist_calculator=Calculator(
            ["F", NeqConfig(variations=["L2"])], featurize=True
        ),
        input_variable_calculator=Calculator(["vorticity"], featurize=True),
    )

    assert input_spec.feature_channels(ChannelDims(D=2, Q=9)) == 11


def test_an_observables_all_spec_has_no_channel_count_until_it_is_resolved() -> None:
    input_spec = InputSpec(
        input_dists=("F",),
        input_observables=(),
        input_observables_all=True,
        input_dist_calculator=None,
        input_variable_calculator=None,
    )

    with pytest.raises(ValueError, match="resolved before model construction"):
        input_spec.feature_channels(ChannelDims(D=2, Q=9))


def test_a_scalar_physics_parameter_is_a_channel_broadcast_on_the_batch() -> None:
    """A fixed-regime rollout has no ``reynolds`` field: the case's own value fills one
    channel of the carrier's batch and grid."""
    out = features(spec("density", "reynolds", dists=("F",)), {"reynolds": 80.0})

    assert out.shape == (2, 9 + 1 + 1, N, N)
    torch.testing.assert_close(
        out[:, -1], torch.full((2, N, N), 80.0, dtype=torch.float64)
    )


def test_a_one_element_tensor_parameter_is_read_as_its_scalar() -> None:
    out = features(spec("density", "reynolds"), {"reynolds": torch.tensor([3.0])})

    torch.testing.assert_close(
        out[:, -1], torch.full((2, N, N), 3.0, dtype=torch.float64)
    )


@pytest.mark.parametrize(
    ("parameters", "error", "message"),
    [
        pytest.param(
            {"reynolds": {"a": 1.0}}, TypeError, "nested mapping", id="nested"
        ),
        pytest.param(
            {"reynolds": torch.ones(2)}, ValueError, "must be scalar", id="vector"
        ),
        pytest.param(
            {}, KeyError, "Missing learned closure input observable", id="missing"
        ),
        pytest.param(
            {"reynolds": None},
            KeyError,
            "Missing learned closure input observable",
            id="none",
        ),
    ],
)
def test_a_parameter_that_is_not_a_scalar_is_not_a_feature(
    parameters: dict[str, object], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        features(spec("density", "reynolds"), parameters)
