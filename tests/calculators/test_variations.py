# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`SingleFieldCalculator`'s reductions (`abs`, `L1`, `L2`, `trace`, `deviatoric`) and the
featurized layouts never write into their inputs.

This is a *coding*-error family, invisible to every value-comparison test: a function that
writes into its argument still returns the right answer for its own caller, and the damage
lands on whoever holds the same tensor afterwards. `BaseCalculator.deviatoric` once aliased
its argument and wrote the diagonal in place; `__call__` applies every configured variation
to the SAME primary tensor, so a config with ``variations: [deviatoric, ...]`` recorded a
corrupted base and a ~0 trace, and the reverse order recorded both correctly.
"""

from __future__ import annotations

from collections.abc import Callable
from operator import attrgetter

import pytest
import torch
from hypothesis import given, settings
from neurde.calculators.populations import (
    MomentumFluxTensor,
)
from neurde.config.components.calculators import (
    MomentumFluxTensorConfig,
)
from neurde.lattice.lattice import Lattice
from tests.support import strategies as st_k
from tests.support.calculators import IN_PLACE_MESSAGE, flux_inputs, is_pure


def _matrix_field(n: int = 4, d: int = 2) -> torch.Tensor:
    """A rank-2 field ``(B, D, D, *spatial)`` with an unmistakably nonzero trace."""
    torch.manual_seed(0)
    x = torch.randn(2, d, d, n, n, dtype=torch.float64)
    idxs = torch.arange(d)
    x[:, idxs, idxs] += 3.0
    return x


def _flux_outputs(
    inputs: tuple[torch.Tensor, torch.Tensor, Lattice], variations: list[str]
) -> dict[str, torch.Tensor]:
    """The outputs of a momentum-flux calculator configured with *variations*."""
    calc = MomentumFluxTensor(
        MomentumFluxTensorConfig.model_validate({"variations": variations})
    )
    return calc.derive(calc.forward(*inputs))


@pytest.mark.parametrize(
    "method",
    [
        "trace",
        "deviatoric",
        "abs",
        "flatten",
        "symmetric_unique",
        "L1",
        "L2",
    ],
)
def test_variation_and_featurize_functions_are_pure(method: str) -> None:
    """No variation, featurization or matrix-norm function writes into its argument."""
    calculator = MomentumFluxTensor(MomentumFluxTensorConfig())
    function: Callable[[torch.Tensor], object] = attrgetter(method)(calculator)
    assert is_pure(function, _matrix_field()), f"{method} {IN_PLACE_MESSAGE}"


@pytest.mark.property
@given(x=st_k.matrix_fields(2))
@settings(max_examples=20)
def test_deviatoric_is_trace_free_and_leaves_the_trace_readable(
    x: torch.Tensor,
) -> None:
    """
    `deviatoric` returns a trace-free tensor and leaves the input's trace intact.

    Before the fix the first held and the second failed: the input's trace came back
    ~0 because it had been subtracted in place.
    """
    calculator = MomentumFluxTensor(MomentumFluxTensorConfig())
    trace_before = calculator.trace(x).clone()

    deviatoric = calculator.deviatoric(x)

    assert float(calculator.trace(deviatoric).abs().max()) < 1e-12
    assert torch.equal(calculator.trace(x), trace_before)


def test_variation_order_does_not_change_recorded_values(d2q9: Lattice) -> None:
    """
    ``[trace, deviatoric]`` and ``[deviatoric, trace]`` record the same tensors.

    ``__call__`` reuses one primary tensor for every variation and for the base label,
    so an in-place variation makes the OUTPUT depend on the order the variations appear
    in the config: a dependence no single-calculator value test can detect.
    """
    inputs = flux_inputs(d2q9)

    forward = _flux_outputs(inputs, ["trace", "deviatoric"])
    reverse = _flux_outputs(inputs, ["deviatoric", "trace"])

    assert set(forward) == set(reverse)
    for key in forward:
        assert torch.equal(forward[key], reverse[key]), (
            f"'{key}' depends on the order variations were configured in"
        )


def test_a_reduction_is_not_the_field_and_the_field_is_unmutated(
    d2q9: Lattice,
) -> None:
    """
    A reduction differs from the field it reduces, and reducing leaves the field alone.

    The calculator's outputs are the reductions only (the field itself is emitted when
    none is configured); an in-place reduction would corrupt the very tensor the next
    reduction, or the caller, reads.
    """
    inputs = flux_inputs(d2q9)
    calc = MomentumFluxTensor(MomentumFluxTensorConfig(variations=["deviatoric"]))
    primary = calc.forward(*inputs)
    before = primary.clone()

    out = calc.derive(primary)

    assert list(out) == ["momentum_flux_tensor_deviatoric"]
    assert torch.equal(primary, before)
    assert not torch.equal(out["momentum_flux_tensor_deviatoric"], primary)


def test_trace_variation_recovers_the_flux_trace(d2q9: Lattice) -> None:
    """
    A configured ``trace`` variation equals the trace of the base tensor.

    Pins the pairing between the two recorded channels, which silently broke when
    deviatoric ran first (the trace channel became ~0 while the base channel still
    looked like a plausible field).
    """
    inputs = flux_inputs(d2q9)
    out = _flux_outputs(inputs, ["deviatoric", "trace"])
    plain = MomentumFluxTensor(MomentumFluxTensorConfig())
    expected = plain.trace(plain.forward(*inputs))
    torch.testing.assert_close(
        out["momentum_flux_tensor_trace"].reshape(expected.shape),
        expected,
        rtol=1e-13,
        atol=0.0,
    )
