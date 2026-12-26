# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/normalization/batch.py`: the `batch` data normalization that a model applies to
the variables it reads, and `neurde/solver/base/input_spec.py`: a clock is never a learned
feature.

The scheme keeps statistics per variable, running statistics as module buffers so they
survive a checkpoint, and an eval-mode model uses what it learned rather than what this
batch happens to hold: `Normalize.data_normalize` over one scheme for each variable. The unit half lives elsewhere: the label and factor tables
in `tests/units/`, the conversion itself in `tests/normalization/test_units_norm.py`.

``input_observables: all`` featurizes every observable, and the clock channels
(``time``, ``dt``, ``time_convection``, ``time_index``) are bookkeeping: a surrogate that
saw them would learn the step count, and a rollout resumed at another index would differ
(this also covers the latent ``time_index`` leak).
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given
from neurde.config.common.normalization import (
    BatchNormalizationConfig,
    NoNormalizationConfig,
)
from neurde.context.numeric import Numeric
from neurde.fields import Fields
from neurde.fields.constants import TIME_KEYS
from neurde.logging import NeurdeProcessLog
from neurde.normalization import AppliedNorms, DataNormalizationMismatchError, Normalize
from neurde.normalization.batch import (
    RUNNING_MOMENTUM,
    BatchStandardization,
    divisor,
)
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base.input_spec import InputSpec
from tests.support import strategies as st_k
from tests.support.assertions import RTOL, present
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.contexts import case_context, grid_context
from tests.support.solvers import fresh_solver_for

N = 4
Q = 9


def test_time_channels_are_excluded_from_learned_features() -> None:
    observables = {
        "density": torch.ones(1, 1, N, N, dtype=torch.float64),
        "velocity": torch.zeros(1, 2, N, N, dtype=torch.float64),
        **{
            key: torch.full((1, 1, N, N), float(i), dtype=torch.float64)
            for i, key in enumerate(sorted(TIME_KEYS))
        },
    }
    fields = Fields.build(
        catalog=None,
        dists={"F": torch.randn(1, Q, N, N, dtype=torch.float64)},
        observables=observables,
    )

    spec = InputSpec(
        input_dists=("F",),
        input_observables=(),
        input_observables_all=True,
        input_dist_calculator=None,
        input_variable_calculator=None,
    )

    features = spec.build_features(
        fields,
        solver=kinetic_solver_of(fresh_solver_for("testing/minimal_weakly")),
        parameters={},
        component="learned closure",
    )

    # F (9) + density (1) + velocity (2): every TIME_KEYS leaf is dropped.
    assert features.shape[1] == Q + 1 + 2


def model(*, per_channel: bool = False, normalizes: bool = True) -> Normalize:
    """A bare model with one consumed partition, so the subject is the transform."""
    out = Normalize(
        context=grid_context((4, 4)),
        data_normalization=(
            BatchNormalizationConfig(per_channel=per_channel)
            if normalizes
            else NoNormalizationConfig()
        ),
        logger=NeurdeProcessLog.null("neurde.tests"),
    )
    out.consumes = ("observables",)
    return out


def fields(**observables: torch.Tensor) -> Fields:
    return Fields.ephemeral(
        observables=observables, units="lattice", data_normalization="none"
    )


def normalize(net: Normalize, carrier: Fields) -> AppliedNorms:
    """Apply the data normalization alone, and return its record."""
    applied = AppliedNorms(source=net.context, source_units="lattice")
    net.data_normalize(carrier, applied)
    return applied


def statistic(net: Normalize, variable: str, which: str = "mean") -> torch.Tensor:
    """The running statistic that *net* holds of an observable."""
    return dict(net.named_buffers())[
        f"data_normalizations.observables_{variable}.data_running_{which}"
    ]


def rand(*shape: int, seed: int = 0) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.rand(*shape, dtype=torch.float64)


# ------------------------------- what it computes ------------------------------- #


@pytest.mark.parametrize(
    "shape",
    [(2, 3, 4, 4), (1, 1, 3, 3), (2, 1, 4, 4, 4)],
    ids=["batch", "single_sample", "three_dimensional"],
)
def test_global_statistics_reduce_every_axis(shape: tuple[int, ...]) -> None:
    """One mean and one deviation for the whole variable, whatever its shape."""
    value = rand(*shape)
    carrier = fields(density=value.clone())
    net = model(per_channel=False)

    normalize(net, carrier)

    expected = (value - value.mean()) / value.std()
    assert torch.allclose(carrier.observables["density"], expected)


def test_per_channel_statistics_keep_the_channel_axis() -> None:
    """A vector field gets one statistic per component."""
    value = rand(2, 3, 4, 4)
    carrier = fields(velocity=value.clone())
    net = model(per_channel=True)

    normalize(net, carrier)

    dims = [0, 2, 3]
    mean = value.mean(dim=dims, keepdim=True)
    std = value.std(dim=dims, keepdim=True)
    assert torch.allclose(carrier.observables["velocity"], (value - mean) / std)


@pytest.mark.property
@pytest.mark.parametrize("per_channel", [False, True])
@given(value=st_k.signed_tensor((2, 3, 5, 5), bound=100.0))
def test_the_transform_round_trips(per_channel: bool, value: torch.Tensor) -> None:
    carrier = fields(density=value.clone())
    net = model(per_channel=per_channel)

    net.data_denormalize(carrier, normalize(net, carrier))

    torch.testing.assert_close(
        carrier.observables["density"], value, rtol=RTOL, atol=1e-10
    )


def test_each_variable_gets_its_own_statistics() -> None:
    """Two variables on different scales must not share a mean."""
    small = rand(1, 1, 4, 4, seed=1)
    large = 1000.0 * rand(1, 1, 4, 4, seed=2)
    carrier = fields(density=small.clone(), pressure=large.clone())
    net = model()

    normalize(net, carrier)

    for name in ("density", "pressure"):
        assert float(carrier.observables[name].mean()) == pytest.approx(0.0, abs=1e-9)
        assert float(carrier.observables[name].std()) == pytest.approx(1.0, rel=1e-6)


def test_a_scalar_is_left_alone() -> None:
    """Statistics of a 0-d value mean nothing, so it passes through."""
    carrier = fields(density=rand(2, 1, 4, 4), gamma=torch.tensor(1.4))
    net = model()

    normalize(net, carrier)

    assert carrier.observables["gamma"] == torch.tensor(1.4)


def test_a_time_channel_is_left_alone() -> None:
    """Clocks are not fields: scaling `time` would corrupt a resume."""
    clock = torch.arange(8, dtype=torch.float64).reshape(1, 1, 2, 4)
    carrier = fields(time=clock.clone(), density=rand(1, 1, 2, 4))
    net = model()

    normalize(net, carrier)

    assert torch.equal(carrier.observables["time"], clock)


# ------------------------------- running statistics ------------------------------ #


def test_training_records_running_statistics_as_buffers() -> None:
    """They are buffers so a checkpoint carries them."""
    net = model()
    net.train()
    normalize(net, fields(density=rand(2, 1, 4, 4)))

    assert statistic(net, "density").shape == (1, 1, 1, 1)
    assert statistic(net, "density", "std").shape == (1, 1, 1, 1)


def test_running_statistics_follow_an_exponential_moving_average() -> None:
    net = model()
    net.train()
    batches = [rand(2, 1, 4, 4, seed=s) for s in range(4)]

    mean = None
    for value in batches:
        normalize(net, fields(density=value.clone()))
        batch_mean = value.mean().reshape(1, 1, 1, 1)
        mean = (
            batch_mean
            if mean is None
            else (1 - RUNNING_MOMENTUM) * mean + RUNNING_MOMENTUM * batch_mean
        )

    stored = statistic(net, "density")
    assert torch.allclose(stored, present(mean), atol=1e-12)


def test_eval_uses_the_running_statistics_not_the_batch() -> None:
    """What the model learned, not what this batch happens to hold."""
    net = model()
    net.train()
    normalize(net, fields(density=rand(2, 1, 4, 4, seed=0)))
    learned = statistic(net, "density").clone()

    net.eval()
    other = 50.0 + rand(2, 1, 4, 4, seed=9)
    carrier = fields(density=other.clone())
    normalize(net, carrier)

    std = statistic(net, "density", "std")
    assert torch.allclose(carrier.observables["density"], (other - learned) / std)


def test_eval_without_running_statistics_falls_back_to_the_batch() -> None:
    """A model that has never trained still has to produce something sane."""
    net = model()
    net.eval()
    value = rand(2, 1, 4, 4)
    carrier = fields(density=value.clone())

    normalize(net, carrier)

    expected = (value - value.mean()) / value.std()
    assert torch.allclose(carrier.observables["density"], expected)


@pytest.mark.parametrize("per_channel", [False, True])
def test_running_statistics_survive_a_state_dict_round_trip(
    per_channel: bool,
) -> None:
    trained = model(per_channel=per_channel)
    trained.train()
    for seed in range(3):
        normalize(trained, fields(velocity=rand(2, 2, 4, 4, seed=seed)))

    restored = model(per_channel=per_channel)
    restored.load_state_dict(trained.state_dict())

    before = dict(trained.named_buffers())
    after = dict(restored.named_buffers())
    assert set(before) == set(after)
    for name, value in before.items():
        assert torch.equal(after[name], value), name


def test_a_restored_model_in_eval_reproduces_the_trained_one() -> None:
    trained = model()
    trained.train()
    for seed in range(3):
        normalize(trained, fields(density=rand(2, 1, 4, 4, seed=seed)))

    restored = model()
    restored.load_state_dict(trained.state_dict())

    probe = rand(2, 1, 4, 4, seed=99)
    outputs = []
    for net in (trained, restored):
        net.eval()
        carrier = fields(density=probe.clone())
        normalize(net, carrier)
        outputs.append(carrier.observables["density"])
    assert torch.equal(outputs[0], outputs[1])


def test_a_model_without_a_data_normalization_changes_nothing() -> None:
    carrier = fields(density=rand(2, 1, 4, 4))
    before = carrier.observables["density"].clone()
    net = model(normalizes=False)

    assert not net.has_data_normalization
    assert not normalize(net, carrier)
    assert torch.equal(carrier.observables["density"], before)


# --------------------- adopting another model's statistics ---------------------- #


def _trained(*, per_channel: bool) -> dict[str, torch.Tensor]:
    """A state dict from a model that learned running statistics."""
    trained = model(per_channel=per_channel)
    trained.train()
    normalize(trained, fields(density=rand(2, 3, 4, 4)))
    return trained.state_dict()


def test_a_warm_start_adopts_statistics_for_variables_it_has_not_seen() -> None:
    """The buffers a checkpoint carries are created before the load fills them."""
    fresh = model()
    fresh.load_state_dict(_trained(per_channel=False))
    assert statistic(fresh, "density").shape == (1, 1, 1, 1)


def test_a_different_channel_policy_is_refused_rather_than_adopted() -> None:
    """
    The buffer's shape is the `per_channel` choice, so a mismatch is an error.

    Adopting it silently would leave the model running on per-channel statistics while
    it believes it has one scalar, which nothing downstream could detect.
    """
    fresh = model(per_channel=False)
    fresh.train()
    normalize(fresh, fields(density=rand(2, 3, 4, 4)))
    with pytest.raises(DataNormalizationMismatchError, match="per_channel"):
        fresh.load_state_dict(_trained(per_channel=True))


def test_statistics_are_refused_by_a_model_without_a_data_normalization() -> None:
    """A model without a data normalization would keep the buffers and never use them."""
    fresh = model(normalizes=False)
    with pytest.raises(
        DataNormalizationMismatchError, match="data_normalization.type=.none."
    ):
        fresh.load_state_dict(_trained(per_channel=False))


def test_a_constant_field_normalizes_to_zero_not_to_nan() -> None:
    """No spread divides by the roundoff of the dtype, not by 0 (0 / 0 is NaN)."""
    carrier = fields(density=torch.full((2, 1, 4, 4), 3.0))
    net = model(per_channel=False)

    normalize(net, carrier)

    assert torch.equal(carrier.observables["density"], torch.zeros(2, 1, 4, 4))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_divisor_is_the_deviation_unless_it_is_below_roundoff(
    dtype: torch.dtype,
) -> None:
    eps = torch.finfo(dtype).eps
    std = torch.tensor([0.0, eps / 2, 2 * eps, 1.0], dtype=dtype)

    floored = divisor(std)

    assert torch.equal(floored, torch.tensor([eps, eps, 2 * eps, 1.0], dtype=dtype))


def test_a_first_call_in_eval_mode_records_no_running_statistics() -> None:
    """The scheme of a variable is made at its first call, in the mode of its model."""
    net = model()
    net.eval()

    normalize(net, fields(density=rand(2, 1, 4, 4)))

    assert not list(net.named_buffers())
    net.train()
    normalize(net, fields(density=rand(2, 1, 4, 4)))
    assert statistic(net, "density").shape == (1, 1, 1, 1)


def test_an_inner_model_leaves_what_an_outer_one_normalized() -> None:
    """Two nested brackets normalize once, and the outer one restores the carrier."""
    value = rand(2, 1, 4, 4)
    carrier = fields(density=value.clone())
    outer, inner = model(), model()

    outer_applied = outer.normalize_units_data(carrier)
    normalized = carrier.observables["density"].clone()
    inner_applied = inner.normalize_units_data(carrier)

    assert not inner_applied.data
    assert torch.equal(carrier.observables["density"], normalized)
    inner.denormalize_units_data(carrier, inner_applied)
    assert carrier.data_normalization["observables"] == "batch"
    assert torch.equal(carrier.observables["density"], normalized)
    outer.denormalize_units_data(carrier, outer_applied)
    assert carrier.data_normalization["observables"] == "none"
    torch.testing.assert_close(carrier.observables["density"], value)


def test_a_carrier_that_another_scheme_normalized_is_refused() -> None:
    carrier = Fields.ephemeral(
        dists={"F": rand(2, 9, 4, 4)},
        observables={"density": rand(2, 1, 4, 4)},
        units="lattice",
        data_normalization="none",
    )
    carrier.data_normalization["observables"] = "another"
    net = model()
    net.consumes = ("dists", "observables")

    with pytest.raises(ValueError, match="carries the 'another' data normalization"):
        normalize(net, carrier)

    assert torch.equal(carrier.dists["F"], rand(2, 9, 4, 4))
    assert carrier.data_normalization["dists"] == "none"


def test_the_general_pair_is_the_unit_and_the_data_functions() -> None:
    """`data=False` converts the units alone."""
    value = rand(2, 1, 4, 4)
    whole, by_type, units = (fields(density=value.clone()) for _ in range(3))
    net = model()

    applied = net.normalize_units_data(whole)
    by_hand = AppliedNorms(source=net.context, source_units="lattice")
    net.unit_normalize(by_type, by_hand)
    net.data_normalize(by_type, by_hand)

    assert torch.equal(whole.observables["density"], by_type.observables["density"])
    assert applied.data == by_hand.data == {("observables", "density")}
    assert not net.normalize_units_data(units, data=False).data
    assert torch.equal(units.observables["density"], value)


# ------------------------------ the cells that count ------------------------------ #


@pytest.mark.parametrize("per_channel", [False, True])
def test_the_statistics_are_those_of_the_fluid_cells(per_channel: bool) -> None:
    """The zeros of the solid cells move neither the mean nor the deviation."""
    x = 5.0 + rand(2, 3, 4, 4)
    cells = rand(2, 1, 4, 4, seed=1) > 0.4
    x = torch.where(cells, x, 0.0)
    scheme = BatchStandardization(
        BatchNormalizationConfig(per_channel=per_channel),
        channels=3,
        numeric=Numeric(dtype=torch.float64, device=torch.device("cpu")),
    )

    z = scheme.normalize(x, cells=cells)

    inside = z.movedim(1, -1)[cells[:, 0]]  # (fluid cells, channels)
    dim = 0 if per_channel else None
    torch.testing.assert_close(inside.mean(dim), torch.zeros_like(inside.mean(dim)))
    torch.testing.assert_close(inside.std(dim), torch.ones_like(inside.std(dim)))
    torch.testing.assert_close(scheme.denormalize(z), x)


def test_every_cell_counted_is_the_plain_batch() -> None:
    x = rand(2, 3, 4, 4)
    numeric = Numeric(dtype=torch.float64, device=torch.device("cpu"))
    scheme = BatchStandardization(
        BatchNormalizationConfig(per_channel=True), channels=3, numeric=numeric
    )

    counted = scheme.normalize(x, cells=torch.ones(2, 1, 4, 4, dtype=torch.bool))

    torch.testing.assert_close(counted, scheme.normalize(x))


@pytest.mark.parametrize("fluid", [0, 1, 16])
def test_a_constant_or_absent_fluid_gives_finite_values_and_gradients(
    fluid: int,
) -> None:
    x = torch.ones(1, 2, 4, 4, dtype=torch.float64, requires_grad=True)
    cells = (torch.arange(16) < fluid).reshape(1, 1, 4, 4)
    numeric = Numeric(dtype=torch.float64, device=torch.device("cpu"))
    scheme = BatchStandardization(
        BatchNormalizationConfig(per_channel=True), channels=2, numeric=numeric
    )

    z = scheme.normalize(x, cells=cells)
    z.sum().backward()

    assert torch.isfinite(z).all()
    assert torch.isfinite(present(x.grad)).all()


# --------------------------- what the bracket guarantees --------------------------- #


def test_the_momentum_is_one_tenth_and_the_statistics_hold_no_graph() -> None:
    net = model()
    first, second = (rand(2, 1, 4, 4, seed=s).requires_grad_() for s in (0, 1))

    for value in (first, second):
        normalize(net, fields(density=value))

    running = statistic(net, "density")
    assert not running.requires_grad
    expected = 0.9 * first.mean() + 0.1 * second.mean()
    assert float(running) == pytest.approx(float(expected), rel=1e-12)


def test_a_normalization_is_undone_once() -> None:
    net, carrier = model(), fields(density=rand(2, 1, 4, 4))
    applied = normalize(net, carrier)
    net.data_denormalize(carrier, applied)

    with pytest.raises(RuntimeError, match="no normalize to undo"):
        net.data_denormalize(carrier, applied)


def test_a_leaf_of_one_dimension_is_left_alone() -> None:
    carrier = fields(density=rand(2, 1, 4, 4), weights=rand(5))

    applied = normalize(model(), carrier)

    assert applied.data == {("observables", "density")}
    assert torch.equal(carrier.observables["weights"], rand(5))


def in_case_units() -> tuple[Normalize, Fields, torch.Tensor]:
    """A model with a data normalization, and a carrier in the units of an SI case."""
    net = model()
    net.context = case_context(
        compose_case("testing/minimal_compressible", UNIT_VARIANTS["SI_scaled"])
    )
    velocity = rand(2, 2, 4, 4)
    carrier = Fields.ephemeral(
        observables={"velocity": velocity.clone()},
        units=present(net.context.units.system.name),
        data_normalization="none",
    )
    return net, carrier, velocity


def test_the_data_are_undone_before_the_units() -> None:
    net, carrier, velocity = in_case_units()

    applied = net.normalize_units_data(carrier)
    assert applied.units == {"observables"}
    assert applied.data == {("observables", "velocity")}
    net.denormalize_units_data(carrier, applied)

    torch.testing.assert_close(carrier.observables["velocity"], velocity)


def test_a_refused_carrier_keeps_its_units() -> None:
    net, carrier, velocity = in_case_units()
    carrier.data_normalization["observables"] = "another"
    tag = carrier.units["observables"]

    with pytest.raises(ValueError, match="carries the 'another'"):
        net.normalize_units_data(carrier)

    assert carrier.units["observables"] == tag
    assert torch.equal(carrier.observables["velocity"], velocity)


def test_names_that_differ_only_in_a_separator_have_schemes_of_their_own() -> None:
    values = {"a/b": rand(2, 1, 4, 4), "a_b": 100.0 + rand(2, 1, 4, 4, seed=1)}
    carrier = fields(**{name: value.clone() for name, value in values.items()})
    net = model()

    net.data_denormalize(carrier, normalize(net, carrier))

    for name, value in values.items():
        torch.testing.assert_close(carrier.observables[name], value)
