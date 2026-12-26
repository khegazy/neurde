# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/lbm/collisions/common/learned_collision.py`: what the learned collisions
share, and the scale that a learned entropic or KBC collision makes of its network's
output.

The scale is a departure from BGK in a coordinate that a network reaches with order one:
the output side of the feature normalization gives the departure, and `bound_to_interval`
keeps the scale inside its interval. `entropy_root_core` holds the inverse, for the warm
start of a fixed-point solve.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.collisions.common.base_collision import LearnedScaleCollision
from neurde.config.common.normalization import (
    BatchNormalizationConfig,
    RobustAsinhConfig,
)
from neurde.context.numeric import Numeric
from neurde.context.precision import PrecisionPolicy
from neurde.data.sample import PhysicsBuckets
from neurde.normalization.mean_center_std import MeanCenterStd
from neurde.normalization.robust_asinh import COORDINATE_LIMIT, RobustAsinh
from neurde.solver.lbm.collisions.common.collision_registry import COLLISION_REGISTRY
from neurde.solver.lbm.collisions.common.learned_collision import LearnedCollision
from neurde.solver.lbm.collisions.entropic.entropic import LearnedEntropicBGK
from neurde.solver.lbm.collisions.entropic.learned.entropy_root_core import (
    unbound_scale,
    warm_start_state,
)
from neurde.solver.lbm.collisions.entropic.learned.mlp import MLP
from neurde.solver.lbm.collisions.kbc.kbc import LearnedKBC
from neurde.utils.ml.layers import bound_to_interval
from tests.support.assertions import narrow, present
from tests.support.fields import nonequilibrium_carrier
from tests.support.solvers import (
    learned_entropic_for,
    learned_entropic_overrides,
    standalone_collision_for,
)

DTYPE = torch.float64
NUMERIC = Numeric(dtype=DTYPE, device=torch.device("cpu"))
CASE = "testing/minimal_entropic"


class Scale:
    """
    The two calls that a collision method makes on its network's output, and their inverse.

    The tensors are those of one channel, without the batch and channel axes.
    """

    def __init__(
        self, size: float, lower: float = 1.0, init: float = 2.0, upper: float = 3.0
    ) -> None:
        self.bounds = (lower, init, upper)
        self.scheme = RobustAsinh(
            RobustAsinhConfig(), channels=3, numeric=NUMERIC, output_channels=1
        )
        self.scheme.output_scale.fill_(size)

    def __call__(self, y: torch.Tensor) -> torch.Tensor:
        delta = self.scheme.denormalize(y.reshape(1, 1, -1))
        return bound_to_interval(delta, *self.bounds).reshape(y.shape)

    def state(self, scale: torch.Tensor) -> torch.Tensor:
        delta = unbound_scale(scale, *self.bounds).reshape(1, 1, -1)
        return self.scheme.normalize(delta, output=True).reshape(scale.shape)


def test_an_output_of_zero_is_bgk_and_its_slope_there_is_the_fitted_scale() -> None:
    model = Scale(3e-5)
    y = torch.tensor([-1e-3, 0.0, 1e-3], dtype=DTYPE)

    alpha = model(y)

    assert float(alpha[1]) == 2.0
    torch.testing.assert_close(alpha - 2.0, 3e-5 * y, rtol=1e-6, atol=0.0)


def test_a_decade_of_departure_is_two_and_a_third_units_of_the_coordinate() -> None:
    """``delta = s sinh(y)`` well inside the interval: ``log`` spacing, so a network
    covers departures from 1e-6 to 1e-1 with coordinates of order ten."""
    model = Scale(1e-6)
    y = torch.tensor([4.0, 6.3026, 8.6052], dtype=DTYPE)  # 2.3026 = ln 10

    delta = model(y) - 2.0

    torch.testing.assert_close(
        delta[1] / delta[0], torch.tensor(10.0, dtype=DTYPE), rtol=1e-3, atol=0
    )
    torch.testing.assert_close(
        delta[2] / delta[1], torch.tensor(10.0, dtype=DTYPE), rtol=1e-3, atol=0
    )


def test_the_scale_never_leaves_the_interval_and_ends_at_each_side_s_own_width() -> (
    None
):
    model = Scale(1e-2, lower=1.0, init=1.5, upper=3.0)
    y = torch.tensor([-COORDINATE_LIMIT, -1e3, 0.0, 1e3, COORDINATE_LIMIT], dtype=DTYPE)

    alpha = model(y)

    torch.testing.assert_close(
        alpha, torch.tensor([1.0, 1.0, 1.5, 3.0, 3.0], dtype=DTYPE), atol=1e-12, rtol=0
    )


def test_the_coordinate_of_a_scale_is_the_inverse_of_the_scale_of_a_coordinate() -> (
    None
):
    model = Scale(1e-4, lower=1.0, init=1.5, upper=3.0)
    y = torch.linspace(-9.0, 9.0, 37, dtype=DTYPE)

    recovered = model.state(model(y))

    torch.testing.assert_close(recovered, y, atol=1e-7, rtol=0.0)


def test_a_scale_on_an_edge_has_a_finite_coordinate() -> None:
    model = Scale(1e-3)

    state = model.state(torch.tensor([1.0, 2.0, 3.0], dtype=DTYPE))

    assert torch.isfinite(state).all()
    assert float(state[1]) == 0.0


def test_a_departure_of_1e_6_is_resolved_when_the_network_answers_in_bfloat16() -> None:
    """The network's coordinate is rounded to three digits and the departure it stands
    for is rounded with it, by that relative error and no more: ``y`` is order one, not
    within 1e-6 of a midpoint."""
    delta = torch.tensor([3e-7, 1e-6, 4e-6, 2e-5], dtype=DTYPE)
    model = Scale(1e-6)
    y = model.state(2.0 + delta)

    through_scale = model(y.to(torch.bfloat16)) - 2.0

    relative = (through_scale - delta).abs() / delta
    assert float(relative.max()) < 0.02


def test_the_departure_is_added_to_two_in_the_carriers_precision_not_the_networks() -> (
    None
):
    """
    ``2 + 3e-7`` formed in float32 is off by 40%: its spacing at 2 is 2.4e-7.

    The model forms it in the carrier's float64 and the digits of the departure survive.
    """
    delta = torch.tensor([3e-7], dtype=DTYPE)
    model = Scale(1e-6)
    y = model.state(2.0 + delta)

    in_float32 = (torch.tensor(2.0, dtype=torch.float32) + delta.float()) - 2.0
    in_the_scale = model(y.float()) - 2.0

    assert float((in_float32.double() - delta).abs() / delta) > 0.1
    assert float((in_the_scale - delta).abs() / delta) < 1e-5


def test_the_scale_is_formed_in_the_carriers_precision_whatever_the_network_dtype() -> (
    None
):
    model = Scale(1e-5)

    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        y = torch.tensor([1.0, -2.0], dtype=dtype)
        assert model(y).dtype == DTYPE


def test_the_gradient_through_the_scale_is_finite_even_for_a_runaway_output() -> None:
    model = Scale(1e-5)
    y = torch.tensor([-1e4, -3.0, 0.0, 3.0, 1e4], dtype=DTYPE, requires_grad=True)

    model(y).sum().backward()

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
        model = Scale(scale)
        y = torch.zeros(3, dtype=DTYPE, requires_grad=True)
        model(y).sum().backward()
        assert y.grad is not None
        torch.testing.assert_close(y.grad, torch.full((3,), scale, dtype=DTYPE))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_two_steps_are_the_one_formula_bit_for_bit(dtype: torch.dtype) -> None:
    """``init + w tanh(s sinh(y) / w)``, its gradient, and the inverse, in one expression
    each: splitting them into a normalization and a bound changes no bit."""
    size, (lower, init, upper) = 3e-4, (1.0, 1.7, 3.0)
    model = Scale(size, lower, init, upper)
    y = torch.linspace(-40.0, 40.0, 4001, dtype=dtype, requires_grad=True)
    reference = y.detach().clone().requires_grad_()

    scale = model(y)
    clamped = reference.to(DTYPE).clamp(-COORDINATE_LIMIT, COORDINATE_LIMIT)
    width = torch.where(clamped < 0.0, init - lower, upper - init)
    expected = init + width * torch.tanh(
        model.scheme.output_scale * torch.sinh(clamped) / width
    )
    scale.sum().backward()
    expected.sum().backward()

    assert torch.equal(scale, expected)
    assert torch.equal(present(y.grad), present(reference.grad))
    delta = expected.detach() - init
    width = torch.where(delta < 0.0, init - lower, upper - init)
    eps = torch.finfo(DTYPE).eps
    ratio = torch.clamp(delta / width, -1.0 + eps, 1.0 - eps)
    state = torch.asinh(width * torch.atanh(ratio) / model.scheme.output_scale)
    assert torch.equal(model.state(expected.detach()), state)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_bound_holds_for_every_finite_departure(dtype: torch.dtype) -> None:
    largest = torch.finfo(dtype).max
    delta = torch.tensor([-largest, -1.0, -1e-30, 0.0, 1.0, largest], dtype=dtype)

    scale = bound_to_interval(delta, 1.0, 2.0, 3.0)

    assert (scale >= 1.0).all() and (scale <= 3.0).all()


def test_the_output_side_is_fitted_to_the_median_absolute_departure() -> None:
    departure = 4e-5 * torch.randn(
        8, 1, 32, 32, generator=torch.Generator().manual_seed(0), dtype=DTYPE
    )
    scheme = Scale(1.0).scheme
    scheme.observe(torch.ones(8, 3, 32, 32), departure, cells_per_batch=4096)

    report = scheme.fit()

    assert float(scheme.output_scale) == pytest.approx(0.6745 * 4e-5, rel=0.05)
    assert float(scheme.output_center) == 0.0
    assert scheme.is_fitted(output=True)
    assert report[1].startswith("output scale ")


def test_a_teacher_that_is_exactly_bgk_leaves_the_output_scale_at_one() -> None:
    scheme = Scale(1.0).scheme
    scheme.observe(torch.ones(2, 3, 8, 8), torch.zeros(2, 1, 8, 8), cells_per_batch=64)

    scheme.fit()

    assert float(scheme.output_scale) == 1.0


# --------------------------------- the collisions --------------------------------- #


def learned(method: str, *overrides: str) -> LearnedEntropicBGK:
    """A small learned entropic collision that solves a fixed point or runs an MLP."""
    sizes = (
        {"layer_widths": [-1, 8, 1]}
        if method in ("mlp", "deq")
        else {"hidden_dim": 8, "num_layers": 3}
    )
    return learned_entropic_for(
        CASE, *learned_entropic_overrides(method, **sizes), *overrides
    )


@pytest.mark.parametrize("fitted", [False, True])
def test_a_warm_start_gives_back_the_scale_of_the_last_step(fitted: bool) -> None:
    """The bound and its inverse are in two files, and the output side of an unfitted
    model applies its formula too."""
    model = learned("native_deq")
    if fitted:
        narrow(model.feature_norm, RobustAsinh).output_scale.fill_(3e-3)
    fields = nonequilibrium_carrier()
    last = 2.0 + torch.linspace(-0.9, 0.9, 16, dtype=DTYPE).reshape(1, 1, 4, 4)
    fields.mesoscopic["entropic_scale"] = last

    state = warm_start_state(model, fields, (1, 1, 4, 4))
    scale = bound_to_interval(
        model.feature_denormalize(state), *model.config.scale_bounds
    )

    torch.testing.assert_close(scale, last, rtol=1e-10, atol=0)
    assert not warm_start_state(model, fields, (2, 1, 4, 4)).any()


def test_the_entropic_and_the_kbc_scale_come_from_the_same_glue() -> None:
    """Each type base writes `output_channels` and `output_target`. The two agree."""
    entropic = learned("mlp")
    kbc = standalone_collision_for(
        "testing/minimal_weakly",
        "collision=kbc/numeric/closed_form",
        "model=kbc_mlp",
        "model.collision.layer_widths=[-1,8,1]",
    )
    assert isinstance(kbc, LearnedKBC)
    teacher = 2.0 + 1e-3 * torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)
    target = PhysicsBuckets(
        dists={}, observables={}, mesoscopic={"entropic_scale": teacher}
    )
    empty = PhysicsBuckets(dists={}, observables={}, mesoscopic={})

    assert entropic.output_channels == kbc.output_channels == 1
    assert torch.equal(
        present(entropic.output_target(target)), present(kbc.output_target(target))
    )
    assert entropic.output_target(empty) is kbc.output_target(empty) is None


@pytest.mark.parametrize("method", ["deq", "paper_entropy_root_deq"])
def test_a_deq_on_the_scale_itself_holds_no_output_side(method: str) -> None:
    model = learned(method)

    assert not present(model.feature_norm).has_output_side
    with pytest.raises(ValueError, match="denormalize_output"):
        learned(method, "+model.collision.denormalize_output=true")


@pytest.mark.parametrize("method", ["mlp", "native_deq", "entropy_root_deq"])
@pytest.mark.parametrize("scheme", ["robust_asinh", "mean_center_std", "none"])
def test_the_denormalization_of_the_output_can_be_switched_off(
    scheme: str, method: str
) -> None:
    """The DEQs also take the last step's scale back to their state, at the second step."""
    model = learned(
        method,
        f"+model.collision.feature_normalization={{type: {scheme}}}",
        "+model.collision.denormalize_output=false",
    )
    y = torch.linspace(-2.0, 2.0, 16, dtype=torch.float32).reshape(1, 1, 4, 4)

    assert not present(model.feature_norm).has_output_side
    assert torch.equal(model.feature_denormalize(y), y.double())
    fields = nonequilibrium_carrier()
    for _ in range(2):
        model(fields)
        assert torch.isfinite(fields.mesoscopic["entropic_scale"]).all()


def test_a_scheme_that_cannot_denormalize_an_output_is_refused() -> None:
    with pytest.raises(ValueError, match="denormalize an output"):
        learned("mlp", "+model.collision.feature_normalization={type: batch}")


def test_no_shipped_collision_accepts_a_data_normalization() -> None:
    """Each computes physics on the carrier, which normalized values would falsify."""
    learned("mlp")  # the first lookup fills the registry
    assert COLLISION_REGISTRY
    for cls in COLLISION_REGISTRY.values():
        assert not cls.accepts_data_normalization, cls.__name__


def test_a_scheme_of_batch_statistics_takes_no_filter() -> None:
    """With no acting cell its statistics would be those of an empty tensor."""
    block = {
        "layer_widths": [-1, 8, 1],
        "feature_normalization": {"type": "batch"},
        "denormalize_output": False,
        "filter": {"type": "threshold", "variable": "density", "cutoff": 1.0},
    }

    with pytest.raises(ValueError, match="takes no filter"):
        learned_entropic_for(CASE, *learned_entropic_overrides("mlp", **block))


class AcceptsData(MLP):
    """A collision that says that its bracket applies the data normalization."""

    accepts_data_normalization = True


@pytest.mark.parametrize("accepts", [False, True])
def test_the_bracket_applies_a_data_normalization_only_where_it_is_accepted(
    accepts: bool,
) -> None:
    model = learned("mlp")
    if accepts:
        model.__class__ = AcceptsData
    model.data_normalization = BatchNormalizationConfig()
    fields = nonequilibrium_carrier()
    before = fields.dists["F"].clone()

    with model.normalized(fields, is_normalized=False):
        inside = fields.dists["F"].clone()

    assert torch.equal(inside, before) != accepts
    assert float(inside.std()) == pytest.approx(1.0 if accepts else float(before.std()))
    torch.testing.assert_close(fields.dists["F"], before)
    assert set(fields.data_normalization.values()) == {"none"}


def test_a_collision_without_a_feature_normalization_holds_none() -> None:
    """The config of a fully learned collision has no such key."""
    for cls in COLLISION_REGISTRY.values():
        if issubclass(cls, LearnedCollision):
            assert (cls.output_channels is not None) == issubclass(
                cls, LearnedEntropicBGK | LearnedKBC
            )
    assert "feature_normalization" in LearnedScaleCollision.model_fields


@pytest.mark.parametrize("method", ["mlp", "deq", "native_deq"])
def test_batch_features_leave_the_solid_cells_out(method: str) -> None:
    """The network reads the fluid at order one, however many cells an obstacle fills."""
    model = learned(
        method,
        "+model.collision.feature_normalization={type: batch, per_channel: true}",
        "+model.collision.denormalize_output=false",
    )
    fields = nonequilibrium_carrier()
    grid = fields.dists["F"].shape[2:]
    solid = torch.zeros(grid, dtype=torch.bool)
    solid[:2, :2] = True
    fluid = model.build_features(fields).movedim(1, -1)[:, ~solid]
    for value in (*fields.dists.values(), *fields.observables.values()):
        value[..., solid] = 0.0
    fields.obstacles["fluid_mask"] = ~solid

    model(fields)

    norm = present(model.feature_norm)
    mean = dict(norm.named_buffers())["data_running_mean"].flatten()
    torch.testing.assert_close(mean, fluid.flatten(0, 1).mean(0))
    assert torch.isfinite(fields.mesoscopic["entropic_scale"]).all()


def test_mixed_precision_does_not_round_the_statistics() -> None:
    """The scale of a small feature about a centre of one is lost in float32."""
    model = learned("mlp")
    norm = narrow(model.feature_norm, RobustAsinh)
    norm.center.fill_(1.0 + 1e-10)
    before = {name: value.clone() for name, value in norm.state_dict().items()}

    model.arm_network(PrecisionPolicy(physics=DTYPE, autocast=torch.bfloat16))

    assert next(model.parameters()).dtype == torch.float32
    for name, value in norm.state_dict().items():
        assert torch.equal(value, before[name]) and value.dtype == before[name].dtype


def test_an_output_that_is_not_denormalized_takes_the_dtype_of_the_run() -> None:
    model = learned("mlp", "+model.collision.denormalize_output=false")

    out = model.feature_denormalize(torch.ones(1, 1, 4, 4, dtype=torch.float32))

    assert out.dtype == DTYPE


def test_a_first_solve_starts_from_the_initial_scale() -> None:
    """Under `mean_center_std` that state is not zero, which is the mean of the target."""
    model = learned(
        "native_deq", "+model.collision.feature_normalization={type: mean_center_std}"
    )
    norm = narrow(model.feature_norm, MeanCenterStd)
    norm.output_mean.fill_(0.2)
    norm.output_std.fill_(0.01)
    fields = nonequilibrium_carrier()
    assert "entropic_scale" not in fields.mesoscopic

    state = warm_start_state(model, fields, (1, 1, 4, 4))

    torch.testing.assert_close(
        model.feature_denormalize(state), torch.zeros_like(state), atol=1e-14, rtol=0
    )
