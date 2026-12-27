# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/normalization/scheme.py`: the contract of every normalization scheme, the registry
and what it refuses.

The `mean_center_std` scheme is tested here too: it is the base class
with two statistics.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, cast

import pytest
import torch
from neurde.config.common.normalization import (
    NORMALIZATION_CONFIGS,
    BatchNormalizationConfig,
    MeanCenterStdConfig,
    NormalizationConfigBase,
    RobustAsinhConfig,
)
from neurde.context.numeric import Numeric
from neurde.normalization import (
    NORMALIZATION_REGISTRY,
    InvertibleNormalization,
    Normalization,
    Normalize,
    normalization_class,
    register_normalization,
)
from neurde.normalization.mean_center_std import MeanCenterStd
from neurde.normalization.normalize import data_normalization_class
from pydantic import ValidationError
from tests.support.cases import compose_case
from tests.support.contexts import grid_context

DTYPE = torch.float64
NUMERIC = Numeric(dtype=DTYPE, device=torch.device("cpu"))
SHIPPED = ("none", "batch", "mean_center_std", "robust_asinh")
WITH_OUTPUT = ("none", "mean_center_std", "robust_asinh")
FITTED = ("mean_center_std", "robust_asinh")


def scheme(
    name: str, *, channels: int = 2, output_channels: int | None = None
) -> InvertibleNormalization[Any]:
    config = NORMALIZATION_CONFIGS.validate({"type": name})
    cls = normalization_class(
        config, invertible=True, separate_output=output_channels is not None
    )
    out = cls(
        config, channels=channels, numeric=NUMERIC, output_channels=output_channels
    )
    assert isinstance(out, InvertibleNormalization)
    return out


def cells(channels: int, *, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return 3.0 + 0.2 * torch.randn(4, channels, 8, 8, generator=generator, dtype=DTYPE)


def fit(model: Normalization[Any], *args: torch.Tensor | None) -> list[str]:
    x, *output = args
    assert x is not None
    model.observe(x, *output, cells_per_batch=4096)
    return model.fit()


# ----------------------------------- every scheme ----------------------------------- #


def test_every_config_has_a_scheme_and_every_scheme_a_config() -> None:
    for name in SHIPPED:
        scheme(name)
    assert set(SHIPPED) <= set(NORMALIZATION_REGISTRY)


@pytest.mark.parametrize("name", SHIPPED)
def test_denormalize_undoes_normalize(name: str) -> None:
    x = cells(2)
    model = scheme(name)
    if model.STATISTICS:
        fit(model, x)

    torch.testing.assert_close(model.denormalize(model.normalize(x)), x)


@pytest.mark.parametrize("name", FITTED)
def test_a_state_dict_carries_both_sides_and_their_flags(name: str) -> None:
    x, target = cells(2), 1e-3 * cells(1, seed=1)
    model = scheme(name, output_channels=1)
    fit(model, x, target)
    fresh = scheme(name, output_channels=1)
    assert fresh.needs_fit

    fresh.load_state_dict(model.state_dict())

    assert not fresh.needs_fit
    assert torch.equal(fresh.normalize(x), model.normalize(x))
    z = model.normalize(target, output=True)
    assert torch.equal(fresh.denormalize(z), model.denormalize(z))


@pytest.mark.parametrize("name", FITTED)
def test_a_fitted_side_keeps_its_statistics_when_the_other_is_fitted(name: str) -> None:
    model = scheme(name, output_channels=1)
    phrases = fit(model, cells(2), None)
    features = model.normalize(cells(2))

    assert model.is_fitted() and not model.is_fitted(output=True)
    assert phrases[-1] == "no target for the output: its scale is left at 1"
    fit(model, 100.0 * cells(2, seed=3), cells(1))

    assert not model.needs_fit
    assert torch.equal(model.normalize(cells(2)), features)


@pytest.mark.parametrize("name", WITH_OUTPUT)
def test_the_denormalized_output_is_in_the_dtype_of_the_run(name: str) -> None:
    model = scheme(name, output_channels=1)

    out = model.denormalize(torch.ones(1, 1, 4, dtype=torch.float32))

    assert out.dtype == DTYPE


@pytest.mark.parametrize("name", FITTED)
def test_a_tensor_with_other_channels_is_refused_by_the_fit(name: str) -> None:
    model = scheme(name)
    with pytest.raises(ValueError, match="observed 3"):
        model.observe(cells(3), cells_per_batch=8)
    with pytest.raises(ValueError, match="observed 1"):  # it has no output side
        model.observe(cells(2), cells(1), cells_per_batch=8)


# --------------------------------- mean_center_std --------------------------------- #


def mean_center_std(**kwargs: Any) -> MeanCenterStd:
    out = scheme("mean_center_std", **kwargs)
    assert isinstance(out, MeanCenterStd)
    return out


def test_the_mean_is_removed_and_the_spread_divided_out() -> None:
    x = cells(2)
    model = mean_center_std()
    assert torch.equal(model.normalize(x), x)

    fit(model, x)
    z = model.normalize(x).movedim(1, 0).reshape(2, -1)

    torch.testing.assert_close(z.mean(dim=1), torch.zeros(2, dtype=DTYPE))
    torch.testing.assert_close(z.square().mean(dim=1), torch.ones(2, dtype=DTYPE))


def test_the_output_is_descaled_and_the_mean_of_the_target_added_back() -> None:
    target = cells(1, seed=1)
    model = mean_center_std(output_channels=1)
    fit(model, cells(2), target)
    z = torch.tensor([[[0.0, 1.0, -2.0]]], dtype=DTYPE)

    out = model.denormalize(z)

    mean, std = target.mean(), target.std(correction=0)
    torch.testing.assert_close(out, z * std + mean)


@pytest.mark.parametrize(
    ("bad", "mean"),
    [
        pytest.param(torch.full((4, 1, 8, 8), 0.3), 0.3, id="constant"),
        pytest.param(torch.full((4, 1, 8, 8), torch.inf), 0.0, id="no_finite_cell"),
    ],
)
def test_a_channel_without_a_spread_is_divided_by_one(
    bad: torch.Tensor, mean: float
) -> None:
    model = mean_center_std()

    fit(model, torch.cat([cells(1), bad.to(DTYPE)], dim=1))

    assert float(model.std[1]) == 1.0
    assert float(model.mean[1]) == pytest.approx(mean)
    assert float(model.std[0]) == pytest.approx(0.2, rel=0.2)


def test_an_infinite_cell_is_left_out_of_the_statistics() -> None:
    x = cells(1)
    finite = x.flatten()[1:]
    x[0, 0, 0, 0] = torch.inf
    model = mean_center_std(channels=1)

    fit(model, x)

    assert float(model.mean) == pytest.approx(float(finite.mean()))
    assert float(model.std) == pytest.approx(float(finite.std(correction=0)))


# ----------------------------- the registry and the configs ----------------------------- #


def test_an_unknown_name_lists_the_registered_ones() -> None:
    with pytest.raises(ValidationError, match="robust_asinh"):
        compose_case("testing/minimal", ["data_normalization.type=nope"])


@pytest.mark.parametrize("key", ["data_normalization", "collision"])
def test_null_is_no_way_to_switch_a_normalization_off(key: str) -> None:
    with pytest.raises(ValidationError):
        if key == "collision":
            compose_case(
                "testing/minimal_entropic",
                ["model=entropic_mlp", "+model.collision.feature_normalization=null"],
                task="train_collision",
            )
        else:
            compose_case("testing/minimal", ["data_normalization=null"])


def test_a_scheme_that_needs_a_fit_is_refused_as_a_data_normalization() -> None:
    for config in (MeanCenterStdConfig(), RobustAsinhConfig()):
        with pytest.raises(ValueError, match="no pre-pass fits a data normalization"):
            data_normalization_class(config)
    assert data_normalization_class(BatchNormalizationConfig())


class LogConfig(NormalizationConfigBase):
    type: str = "test_log"


class Log(Normalization[LogConfig]):
    """A scheme with no `denormalize`, which normalizes features only."""

    def normalize(
        self,
        x: torch.Tensor,
        *,
        output: bool = False,
        cells: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return x.abs().log1p()


@pytest.fixture
def plugin() -> Iterator[None]:
    register_normalization("test_log")(Log)
    yield
    del NORMALIZATION_REGISTRY["test_log"]


@pytest.mark.usefixtures("plugin")
def test_a_plugin_scheme_is_found_and_refused_where_it_cannot_serve() -> None:
    assert normalization_class(LogConfig()) is Log
    with pytest.raises(ValueError, match="be undone"):
        normalization_class(LogConfig(), invertible=True)
    with pytest.raises(ValueError, match="denormalize an output"):
        normalization_class(LogConfig(), separate_output=True)


@pytest.mark.usefixtures("plugin")
def test_a_name_is_registered_once_and_for_a_scheme_only() -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        register_normalization("test_log")(MeanCenterStd)
    with pytest.raises(TypeError, match="subclass"):
        register_normalization("test_other")(cast("type[MeanCenterStd]", dict))


class GainConfig(NormalizationConfigBase):
    type: str = "test_gain"


class Gain(InvertibleNormalization[GainConfig]):
    """A data normalization that keeps one number for each channel, of shape `(C,)`."""

    def __init__(self, config: GainConfig, *, channels: int, **kwargs: Any) -> None:
        super().__init__(config, channels=channels, **kwargs)
        self.register_buffer("gain", torch.full((channels,), 2.0, dtype=DTYPE))


@pytest.fixture
def gain() -> Iterator[None]:
    register_normalization("test_gain")(Gain)
    yield
    del NORMALIZATION_REGISTRY["test_gain"]


@pytest.mark.usefixtures("gain")
def test_a_checkpoint_creates_a_plugin_scheme_with_the_channels_it_had() -> None:
    model = Normalize(context=grid_context((4, 4)), data_normalization=GainConfig())
    key = "data_normalizations.dists_F.gain"

    model.load_state_dict({key: torch.arange(9, dtype=DTYPE)})

    assert torch.equal(model.state_dict()[key], torch.arange(9, dtype=DTYPE))


@pytest.mark.parametrize("name", FITTED)
def test_the_statistics_take_the_dtype_of_what_they_act_on(name: str) -> None:
    model = scheme(name)
    fit(model, cells(2))

    assert model.normalize(cells(2).float()).dtype == torch.float32


def test_a_spread_below_one_rounding_unit_of_the_mean_is_none() -> None:
    """A float32 run cannot resolve it: dividing by it would hand the network noise."""
    numeric = Numeric(dtype=torch.float32, device=torch.device("cpu"))
    model = MeanCenterStd(MeanCenterStdConfig(), channels=1, numeric=numeric)
    x = 1.0 + 1e-9 * torch.arange(64, dtype=DTYPE).reshape(1, 1, 8, 8) / 64

    fit(model, x)

    assert float(model.std) == 1.0
