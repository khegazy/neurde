# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The front end of a learned model's features (`neurde/normalization/front_end.py`): a
frozen robust centre and scale per channel, then ``asinh``, in the carrier's
precision."""

from __future__ import annotations

import math
from typing import Literal

import pytest
import torch
from neurde.config.common.normalization import FrontEndConfig
from neurde.context.numeric import Numeric
from neurde.normalization.front_end import FeatureFrontEnd

DTYPE = torch.float64
NUMERIC = Numeric(dtype=DTYPE, device=torch.device("cpu"))


def front_end(
    channels: int, transform: Literal["asinh", "none"] = "asinh"
) -> FeatureFrontEnd:
    config = FrontEndConfig(transform=transform, cells_per_batch=4096)
    return FeatureFrontEnd(channels, config, numeric=NUMERIC)


def heavy_tailed(shape: tuple[int, ...], *, seed: int = 0) -> torch.Tensor:
    """Channel 0 is a density near 1, channel 1 a nonequilibrium departure of 1e-6 with
    a tail a thousand scales out."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g, dtype=DTYPE)
    x[:, 0] = 1.0 + 0.01 * x[:, 0]
    x[:, 1] = 1e-6 * x[:, 1]
    x[:, 1, ..., ::50] = 1e-3
    return x


def test_a_front_end_that_has_not_been_fitted_passes_the_features_through() -> None:
    features = heavy_tailed((2, 2, 8, 8))

    out = front_end(2)(features)

    assert out is features


def test_a_fitted_front_end_puts_every_channel_at_order_one_whatever_its_units() -> (
    None
):
    features = heavy_tailed((4, 2, 64, 64))
    model = front_end(2)
    model.observe(features)
    model.fit()

    out = model(features)

    # The median is at zero and the median absolute deviation is about 0.67 for each
    # channel, a density of 1 and a departure of 1e-6 alike.
    median = out.movedim(1, 0).reshape(2, -1).median(dim=1).values
    mad = (
        (out - median.view(1, 2, 1, 1))
        .abs()
        .movedim(1, 0)
        .reshape(2, -1)
        .median(dim=1)
        .values
    )
    torch.testing.assert_close(median, torch.zeros(2, dtype=DTYPE), atol=5e-2, rtol=0)
    assert (mad > 0.3).all() and (mad < 1.0).all()
    # The tail a thousand scales out is compressed to the order of a log of that.
    assert float(out[:, 1].abs().max()) < 10.0
    assert float(features[:, 1].abs().max() / model.scale[1]) > 500.0


def test_the_transform_is_asinh_of_the_centred_scaled_feature() -> None:
    model = front_end(1)
    model.center.fill_(0.5)
    model.scale.fill_(0.25)
    model.fitted.fill_(True)
    model.is_fitted = True
    x = torch.tensor([[[0.5, 0.75, 0.25, 5.5]]], dtype=DTYPE).reshape(1, 1, 4)

    out = model(x)

    torch.testing.assert_close(
        out.flatten(), torch.asinh(torch.tensor([0.0, 1.0, -1.0, 20.0], dtype=DTYPE))
    )


def test_it_is_the_identity_to_first_order_and_logarithmic_in_the_tail() -> None:
    model = front_end(1)
    model.fitted.fill_(True)
    model.is_fitted = True
    small = torch.tensor([1e-4], dtype=DTYPE).reshape(1, 1, 1)
    large = torch.tensor([1e8], dtype=DTYPE).reshape(1, 1, 1)

    assert float(model(small)) == pytest.approx(1e-4, rel=1e-8)
    assert float(model(large)) == pytest.approx(math.log(2e8), rel=1e-9)


def test_the_transform_is_odd_and_monotone() -> None:
    model = front_end(1)
    model.scale.fill_(1e-3)
    model.fitted.fill_(True)
    model.is_fitted = True
    x = torch.linspace(-1.0, 1.0, 101, dtype=DTYPE).reshape(1, 1, -1)

    out = model(x)

    torch.testing.assert_close(out, -model(-x))
    assert (out.diff(dim=-1) > 0).all()


def test_transform_none_leaves_a_fitted_model_alone() -> None:
    features = heavy_tailed((2, 2, 8, 8))
    model = front_end(2, "none")
    model.observe(features)
    model.fit()

    assert model(features) is features


def test_the_fit_lives_in_the_state_dict_and_a_loaded_model_uses_it() -> None:
    """What was fitted travels with the checkpoint: a fresh model that loads it
    transforms as the fitted one did, and nothing is refitted."""
    features = heavy_tailed((4, 2, 32, 32))
    fitted = front_end(2)
    fitted.observe(features)
    fitted.fit()

    fresh = front_end(2)
    assert not fresh.is_fitted
    fresh.load_state_dict(fitted.state_dict())

    assert fresh.is_fitted
    torch.testing.assert_close(fresh(features), fitted(features))
    assert sorted(fitted.state_dict()) == ["center", "fitted", "scale"]


def test_the_features_stay_in_the_carriers_precision_whatever_the_buffers_are() -> None:
    """A model cast to float32 for its network keeps the features it was handed in the
    carrier's dtype: the front end does not narrow them."""
    features = heavy_tailed((2, 2, 8, 8))
    model = front_end(2)
    model.observe(features)
    model.fit()
    model.to(dtype=torch.float32)

    out = model(features)

    assert out.dtype == torch.float64
    assert model.scale.dtype == torch.float32


def test_a_departure_of_one_millionth_is_not_rounded_against_the_density() -> None:
    """Centring and scaling in the carrier's precision keeps the digits of a feature a
    millionth the size of its neighbour: the output resolves a relative change of 1e-6 in
    the departure."""
    features = heavy_tailed((2, 2, 16, 16))
    model = front_end(2)
    model.observe(features)
    model.fit()

    base = model(features)
    bumped = features.clone()
    bumped[:, 1] = features[:, 1] * (1.0 + 1e-6)
    delta = (model(bumped) - base)[:, 1]

    z = (features[:, 1] - model.center[1]) / model.scale[1]
    expected = (features[:, 1] * 1e-6 / model.scale[1]) / torch.sqrt(1 + z**2)
    assert float(delta.abs().max()) > 0.0
    torch.testing.assert_close(delta, expected, rtol=1e-3, atol=1e-14)


def test_fitting_without_a_batch_is_an_error() -> None:
    with pytest.raises(ValueError, match="observed no features"):
        front_end(2).fit()


def test_the_fit_reports_the_channels_that_could_not_be_scaled() -> None:
    features = torch.zeros(2, 3, 8, 8, dtype=DTYPE)
    features[:, 0] = torch.randn(
        2, 8, 8, dtype=DTYPE, generator=torch.Generator().manual_seed(1)
    )
    features[:, 1] = 0.3
    features[:, 2, 0, 0] = 1.0
    model = front_end(3)
    model.observe(features)

    report = model.fit()

    assert report["constant"].tolist() == [False, True, False]
    assert report["fallback"].tolist() == [False, True, True]
    assert (report["scale"] > 0).all()
