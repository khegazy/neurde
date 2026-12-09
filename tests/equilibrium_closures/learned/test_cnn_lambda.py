# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The CNN-lambda method of the learned equilibrium
(`neurde.equilibrium_closures.learned.cnn_lambda`): a convolutional coefficient map over
the grid and a dense basis over the lattice velocities, combined into one logit per node
and link."""

from __future__ import annotations

import pytest
import torch
from neurde.config.components.learned_closure import CNNLambdaMethodConfig
from neurde.equilibrium_closures.learned.cnn_lambda import CNNLambdaMethod
from tests.support.contexts import CPU64

F64 = torch.float64


def method() -> CNNLambdaMethod:
    torch.manual_seed(0)
    return CNNLambdaMethod(
        model_config=CNNLambdaMethodConfig(
            activation="relu",
            coeff_conv_layers=[4, 8, 6],
            coeff_kernels=3,
            basis_layers=[2, 8, 6],
        ),
        n_dims=2,
        numeric=CPU64,
    )


def test_a_logit_is_given_to_every_link_of_every_node() -> None:
    features = torch.randn(2, 4, 5, 6, dtype=F64)
    links = torch.randn(9, 2, dtype=F64)

    out = method()(features, links, 2)

    assert out.shape == (2, 9, 5, 6)
    assert bool(out.abs().amax() > 0.0)


def test_a_logit_is_the_coefficients_of_its_node_times_the_basis_of_its_link() -> None:
    features = torch.randn(1, 4, 5, 6, dtype=F64)
    links = torch.randn(9, 2, dtype=F64)
    net = method()

    out = net(features, links, 2)

    coefficients = net.lambda_net(features)
    basis = net.basis(links)
    expected = torch.einsum("bp...,qp->bq...", coefficients, basis)
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize(
    ("renormalization", "starts_at_zero"),
    [("exponential", True), ("softmax_mass", True), ("identity", False)],
)
def test_a_positive_renormalization_starts_from_the_uniform_map(
    renormalization: str, starts_at_zero: bool
) -> None:
    """``exp(0)`` is the weights: a renormalization that exponentiates its logits needs
    the coefficient head at zero, or it blows up on a large grid."""
    features = torch.randn(1, 4, 5, 6, dtype=F64)
    links = torch.randn(9, 2, dtype=F64)
    net = method()

    net.initialize_for_renormalization(renormalization)
    out = net(features, links, 2)

    assert bool(out.abs().amax() == 0.0) is starts_at_zero


def test_a_method_armed_in_a_dtype_holds_its_networks_in_it() -> None:
    net = method()

    net.arm(torch.float32)

    assert {p.dtype for p in net.parameters()} == {torch.float32}
