# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The chart of a learned stabilizer's output
(`neurde/solver/lbm/collisions/common/chart.py`): the scale as a departure from BGK, in a
coordinate a network reaches with order one, formed in the carrier's precision."""

from __future__ import annotations

import pytest
import torch
from neurde.config.common.normalization import FrontEndConfig
from neurde.context.numeric import Numeric
from neurde.solver.lbm.collisions.common.chart import COORDINATE_LIMIT, AlphaChart

DTYPE = torch.float64
NUMERIC = Numeric(dtype=DTYPE, device=torch.device("cpu"))


def chart(
    alpha_min: float = 1.0, alpha_init: float = 2.0, alpha_max: float = 3.0
) -> AlphaChart:
    return AlphaChart(
        alpha_min,
        alpha_init,
        alpha_max,
        numeric=NUMERIC,
        fit=FrontEndConfig(cells_per_batch=4096),
    )


def fitted(scale: float, **bounds: float) -> AlphaChart:
    model = chart(**bounds)
    model.scale.fill_(scale)
    model.fitted.fill_(True)
    return model


def test_the_origin_of_the_chart_is_bgk_and_its_slope_there_is_the_fitted_scale() -> (
    None
):
    model = fitted(3e-5)
    y = torch.tensor([-1e-3, 0.0, 1e-3], dtype=DTYPE)

    alpha = model.alpha(y)

    assert float(alpha[1]) == 2.0
    torch.testing.assert_close(alpha - 2.0, 3e-5 * y, rtol=1e-6, atol=0.0)


def test_a_decade_of_departure_is_two_and_a_third_units_of_the_coordinate() -> None:
    """``delta = s sinh(y)`` well inside the interval: ``log`` spacing, so a network
    covers departures from 1e-6 to 1e-1 with coordinates of order ten."""
    model = fitted(1e-6)
    y = torch.tensor([4.0, 6.3026, 8.6052], dtype=DTYPE)  # 2.3026 = ln 10

    delta = model.alpha(y) - 2.0

    torch.testing.assert_close(
        delta[1] / delta[0], torch.tensor(10.0, dtype=DTYPE), rtol=1e-3, atol=0
    )
    torch.testing.assert_close(
        delta[2] / delta[1], torch.tensor(10.0, dtype=DTYPE), rtol=1e-3, atol=0
    )


def test_the_scale_never_leaves_the_interval_and_ends_at_each_side_s_own_width() -> (
    None
):
    model = fitted(1e-2, alpha_min=1.0, alpha_init=1.5, alpha_max=3.0)
    y = torch.tensor([-COORDINATE_LIMIT, -1e3, 0.0, 1e3, COORDINATE_LIMIT], dtype=DTYPE)

    alpha = model.alpha(y)

    torch.testing.assert_close(
        alpha, torch.tensor([1.0, 1.0, 1.5, 3.0, 3.0], dtype=DTYPE), atol=1e-12, rtol=0
    )


def test_the_coordinate_of_a_scale_is_the_inverse_of_the_scale_of_a_coordinate() -> (
    None
):
    model = fitted(1e-4, alpha_min=1.0, alpha_init=1.5, alpha_max=3.0)
    y = torch.linspace(-9.0, 9.0, 37, dtype=DTYPE)

    recovered = model.state(model.alpha(y))

    torch.testing.assert_close(recovered, y, atol=1e-7, rtol=0.0)


def test_a_scale_on_an_edge_has_a_finite_coordinate() -> None:
    model = fitted(1e-3)

    state = model.state(torch.tensor([1.0, 2.0, 3.0], dtype=DTYPE))

    assert torch.isfinite(state).all()
    assert float(state[1]) == 0.0


@pytest.mark.parametrize("alpha_init", [1.0, 3.0, 0.5, 3.5])
def test_a_centre_outside_the_open_interval_is_refused(alpha_init: float) -> None:
    with pytest.raises(ValueError, match="alpha_init must lie strictly inside"):
        chart(1.0, alpha_init, 3.0)


def test_a_departure_of_1e_6_is_resolved_when_the_network_answers_in_bfloat16() -> None:
    """The network's coordinate is rounded to three digits and the departure it stands
    for is rounded with it, by that relative error and no more: ``y`` is order one, not
    within 1e-6 of a midpoint."""
    delta = torch.tensor([3e-7, 1e-6, 4e-6, 2e-5], dtype=DTYPE)
    model = fitted(1e-6)
    y = model.state(2.0 + delta)

    through_chart = model.alpha(y.to(torch.bfloat16)) - 2.0

    relative = (through_chart - delta).abs() / delta
    assert float(relative.max()) < 0.02


def test_the_departure_is_added_to_two_in_the_carriers_precision_not_the_networks() -> (
    None
):
    """
    ``2 + 3e-7`` formed in float32 is off by 40%: its spacing at 2 is 2.4e-7.

    The chart forms it in the carrier's float64 and the digits of the departure survive.
    """
    delta = torch.tensor([3e-7], dtype=DTYPE)
    model = fitted(1e-6)
    y = model.state(2.0 + delta)

    in_float32 = (torch.tensor(2.0, dtype=torch.float32) + delta.float()) - 2.0
    in_the_chart = model.alpha(y.float()) - 2.0

    assert float((in_float32.double() - delta).abs() / delta) > 0.1
    assert float((in_the_chart - delta).abs() / delta) < 1e-5


def test_the_scale_is_formed_in_the_carriers_precision_whatever_the_network_dtype() -> (
    None
):
    model = fitted(1e-5)

    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        y = torch.tensor([1.0, -2.0], dtype=dtype)
        assert model.alpha(y).dtype == DTYPE


def test_the_gradient_through_the_chart_is_finite_even_for_a_runaway_output() -> None:
    model = fitted(1e-5)
    y = torch.tensor([-1e4, -3.0, 0.0, 3.0, 1e4], dtype=DTYPE, requires_grad=True)

    model.alpha(y).sum().backward()

    assert y.grad is not None
    assert torch.isfinite(y.grad).all()
    assert float(y.grad[2]) == pytest.approx(1e-5)


def test_the_gradient_at_the_origin_is_the_scale_the_loss_is_normalised_by() -> None:
    """
    ``d alpha / dy = s`` at ``y = 0``: with the loss measured against the typical
    departure ``s``, ``dL/dy`` is order one.

    That is what the fit buys.
    """
    for scale in (1e-6, 1e-3):
        model = fitted(scale)
        y = torch.zeros(3, dtype=DTYPE, requires_grad=True)
        model.alpha(y).sum().backward()
        assert y.grad is not None
        torch.testing.assert_close(y.grad, torch.full((3,), scale, dtype=DTYPE))


def test_the_fit_is_the_median_absolute_departure_of_the_teachers_scale() -> None:
    teacher = 2.0 + 4e-5 * torch.randn(
        8, 1, 32, 32, generator=torch.Generator().manual_seed(0), dtype=DTYPE
    )
    model = chart()
    model.observe(teacher)

    scale = model.fit()

    assert scale == pytest.approx(0.6745 * 4e-5, rel=0.05)
    assert float(model.scale) == scale
    assert bool(model.fitted)


def test_a_teacher_that_is_exactly_bgk_leaves_the_chart_as_it_started() -> None:
    model = chart()
    model.observe(torch.full((2, 1, 8, 8), 2.0, dtype=DTYPE))

    assert model.fit() == 1.0


def test_the_fit_lives_in_the_state_dict() -> None:
    source = fitted(7e-5)

    fresh = chart()
    fresh.load_state_dict(source.state_dict())

    assert bool(fresh.fitted)
    assert float(fresh.scale) == pytest.approx(7e-5)


def test_fitting_without_a_teacher_is_an_error() -> None:
    with pytest.raises(ValueError, match="observed no scale"):
        chart().fit()


def test_a_chart_follows_the_module_to_another_device() -> None:
    """The chart's buffers move with the model; the `Numeric` it was built with does
    not, so the coordinate is taken to the chart's precision and left on its device."""
    model = fitted(1e-5).to("meta")
    y = torch.zeros(3, dtype=torch.float32, device="meta")

    alpha = model.alpha(y)
    state = model.state(alpha)

    assert alpha.device.type == "meta" and alpha.dtype == DTYPE
    assert state.device.type == "meta"
