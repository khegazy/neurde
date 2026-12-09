# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The random-modes forcing law (neurde/forcing/laws/random_modes.py), as a
real solver builds it: the selected modes, the Ornstein-Uhlenbeck state it carries,
its reconstruction and its construction refusals.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from neurde.forcing.laws.random_modes import RandomModesForcingTerm
from tests.support import strategies as st_k
from tests.support.assertions import present
from tests.support.contexts import sharded_domain
from tests.support.externals import single_rank_process_group, spy_on_all_reduce
from tests.support.forcing import (
    RANDOM_MODES,
    forcing_law,
    half_step_velocity,
    momentum_fields,
)

Law = RandomModesForcingTerm
State = dict[str, Any]


def _random_modes(seed: int = 1729, *, maximum_mode: float = 2.0) -> str:
    return (
        f"{{type: random_modes, seed: {seed}, correlation_time: 0.7, variance: 0.04, "
        f"maximum_mode: {maximum_mode}}}"
    )


def _law(
    grid: tuple[int, ...] = (7, 9),
    *,
    seed: int = 1729,
    maximum_mode: float = 2.0,
    precision: str = "float64",
    fresh: bool = False,
) -> Law:
    law = forcing_law(
        _random_modes(seed, maximum_mode=maximum_mode),
        grid=grid,
        precision=precision,
        fresh=fresh,
        kind=RandomModesForcingTerm,
    )
    assert isinstance(law, RandomModesForcingTerm)
    return law


def _evaluate(
    law: Law,
    fields: dict[str, torch.Tensor],
    *,
    dt: float = 0.0,
    step: int | torch.Tensor = 4,
    state: State | None = None,
) -> tuple[dict[str, torch.Tensor], State | None]:
    return law.calculate_sources(fields, dt=dt, step=step, state=state)


def _assert_state_equal(left: State, right: State) -> None:
    assert left.keys() == right.keys()
    for key in left:
        if torch.is_tensor(left[key]):
            assert torch.equal(left[key], right[key])
        else:
            assert left[key] == right[key]


def _solenoidal_projection(law: Law, state: State) -> torch.Tensor:
    coefficients = state["coefficients"]
    wavevectors = law.wavevectors.to(coefficients)[None, :, :, None]
    projection = (coefficients * wavevectors).sum(dim=2, keepdim=True)
    projection = projection / wavevectors.square().sum(dim=2, keepdim=True)
    return coefficients - wavevectors * projection


SHAPES = [
    pytest.param((9, 11), id="2d"),
    pytest.param((7, 9, 11), id="3d"),
]


# ------------------------------- the factory --------------------------------- #


def test_random_modes_law_is_built_from_the_authored_config() -> None:
    law = _law((7, 9), seed=31)

    assert law.config.correlation_time == 0.7
    assert law.config.variance == 0.04
    assert law.config.seed == 31


def test_wavevectors_follow_the_solver_domain() -> None:
    """The forced wavevectors are ``2 pi k / L`` of the solver's own box, per axis."""
    wide = _law((8, 16))
    square = _law((8, 8))

    torch.testing.assert_close(wide.wavevectors[:, 0], square.wavevectors[:, 0])
    torch.testing.assert_close(wide.wavevectors[:, 1], square.wavevectors[:, 1] / 2)


# ------------------------------ mode selection ------------------------------- #


def test_maximum_mode_is_a_radial_cutoff_on_the_global_grid() -> None:
    """The forced modes are the half-space of integer wavevectors inside the radius, the
    same for the serial law and for one rank of a decomposed grid."""
    serial = _law((16, 16, 16))
    with single_rank_process_group():
        domain = sharded_domain((16, 16, 16), mesh_shape=(1, 1, 2))
        decomposed = forcing_law(
            _random_modes(),
            grid=(16, 16, 16),
            domain=domain,
            kind=RandomModesForcingTerm,
        )
    assert isinstance(decomposed, RandomModesForcingTerm)

    modes = serial.mode_indices.cpu()
    squared_radii = modes.square().sum(dim=1)
    assert modes.shape == (16, 3)
    assert bool((squared_radii <= 4).all())
    assert bool((squared_radii == 4).any())
    assert not bool(((modes.abs() == torch.tensor([2, 1, 0])).all(dim=1)).any())
    for mode in modes.tolist():
        assert next(value for value in mode if value) > 0
    assert torch.equal(decomposed.mode_indices, serial.mode_indices)


@pytest.mark.parametrize(
    ("grid", "maximum_mode", "message"),
    [
        pytest.param((4, 16, 16), 2.0, "below every grid Nyquist", id="above-nyquist"),
        pytest.param((8, 8, 8), 0.5, "selects no nonzero", id="selects-nothing"),
    ],
)
def test_construction_refuses_a_cutoff_the_grid_cannot_carry(
    grid: tuple[int, ...], maximum_mode: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _law(grid, maximum_mode=maximum_mode)


def test_local_window_must_fit_inside_the_global_grid() -> None:
    """A rank window past the global grid would reconstruct phantom cells."""
    with single_rank_process_group():
        whole = sharded_domain((8, 8, 8), mesh_shape=(1, 1, 2))
        past_the_edge = dataclasses.replace(
            whole,
            local_grid=(4, 4, 4),
            global_start=(6, 6, 6),
            global_end=(10, 10, 10),
            spatial_slice=(slice(6, 10),) * 3,
        )
        with pytest.raises(ValueError, match="fit inside global_shape"):
            forcing_law(
                RANDOM_MODES,
                grid=(8, 8, 8),
                domain=past_the_edge,
                kind=RandomModesForcingTerm,
            )


# ------------------------------ the spectrum --------------------------------- #


@pytest.fixture(params=SHAPES)
def spectrum_case(request: pytest.FixtureRequest) -> tuple[Law, State, torch.Tensor]:
    """A law, its state at one step, and the spectrum of its acceleration."""
    shape: tuple[int, ...] = request.param
    law = _law(shape)
    fields = momentum_fields(shape, nonuniform=False)
    sources, state = _evaluate(law, fields)
    assert state is not None
    acceleration = sources["momentum"] / fields["density"]
    spectrum = torch.fft.fftn(acceleration, dim=tuple(range(2, acceleration.ndim)))
    return law, state, spectrum


def _mode_slots(
    law: Law, shape: tuple[int, ...]
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    return [
        (
            tuple(int(v) % n for v, n in zip(mode, shape, strict=True)),
            tuple((-int(v)) % n for v, n in zip(mode, shape, strict=True)),
        )
        for mode in law.mode_indices
    ]


def test_acceleration_has_fft_support_only_on_the_selected_modes(
    spectrum_case: tuple[Law, State, torch.Tensor],
) -> None:
    law, _, spectrum = spectrum_case
    shape = tuple(spectrum.shape[2:])
    allowed = torch.zeros(shape, dtype=torch.bool)
    allowed[(0,) * len(shape)] = True
    amplitudes = []
    for positive, negative in _mode_slots(law, shape):
        allowed[positive] = True
        allowed[negative] = True
        amplitudes.append(spectrum[(slice(None), slice(None), *positive)].abs().amax())

    assert spectrum[..., ~allowed].abs().amax() < 2.0e-10
    assert min(amplitudes) > 1.0e-8


def test_acceleration_is_solenoidal_with_zero_mean(
    spectrum_case: tuple[Law, State, torch.Tensor],
) -> None:
    law, _, spectrum = spectrum_case
    shape = tuple(spectrum.shape[2:])
    for (positive, _), wavevector in zip(_mode_slots(law, shape), law.wavevectors):
        amplitude = spectrum[(slice(None), slice(None), *positive)]
        divergence = (amplitude * wavevector.to(dtype=amplitude.real.dtype)).sum(dim=1)
        torch.testing.assert_close(
            divergence, torch.zeros_like(divergence), atol=2.0e-10, rtol=0.0
        )
    mean_mode = spectrum[(slice(None), slice(None), *((0,) * len(shape)))]
    torch.testing.assert_close(
        mean_mode, torch.zeros_like(mean_mode), atol=2.0e-10, rtol=0.0
    )


def test_acceleration_power_is_parseval_exact(
    spectrum_case: tuple[Law, State, torch.Tensor],
) -> None:
    """Spatial mean square = spectral sum = twice the projected coefficient power."""
    law, state, spectrum = spectrum_case
    shape = tuple(spectrum.shape[2:])
    acceleration = torch.fft.ifftn(spectrum, dim=tuple(range(2, spectrum.ndim))).real
    spatial = acceleration.square().sum(dim=1).flatten(1).mean(dim=1)
    spectral = (
        spectrum.abs().square().sum(dim=1).flatten(1).sum(dim=1) / math.prod(shape) ** 2
    )
    coefficients = 2 * _solenoidal_projection(law, state).square().sum(dim=(1, 2, 3))

    torch.testing.assert_close(spatial, spectral, atol=2.0e-13, rtol=2.0e-13)
    torch.testing.assert_close(spatial, coefficients, atol=2.0e-12, rtol=2.0e-12)


@pytest.mark.property
@pytest.mark.parametrize("shape", SHAPES)
@given(seed=st_k.seeds())
@settings(max_examples=5)
def test_selected_modes_are_solenoidal_for_any_seed(
    shape: tuple[int, ...], seed: int
) -> None:
    """Whatever the seed, the state's coefficients are transverse to their
    wavevector."""
    law = _law(shape, seed=seed)
    _, state = _evaluate(law, momentum_fields(shape))
    assert state is not None

    longitudinal = (
        state["coefficients"] * law.wavevectors.to(torch.float64)[None, :, :, None]
    ).sum(dim=2)
    torch.testing.assert_close(
        longitudinal, torch.zeros_like(longitudinal), atol=1.0e-12, rtol=0.0
    )


@pytest.mark.parametrize("maximum_mode", [2.0, 3.0])
def test_reconstruction_fft_coefficients_have_the_documented_complex_sign(
    maximum_mode: float,
) -> None:
    """The reconstruction places ``c`` at ``+k`` and ``conj(c)`` at ``-k`` of the FFT
    (times the cell count), for every selected mode, one mode at a time: a larger cutoff
    exercises more modes through the same matrix product."""
    shape = (7, 9, 11)
    law = _law(shape, maximum_mode=maximum_mode)
    _, state = _evaluate(law, momentum_fields(shape), step=9)
    assert state is not None

    field = law.reconstruct(state["coefficients"])

    spectrum = torch.fft.fftn(field, dim=(2, 3, 4))
    coefficients = torch.complex(
        state["coefficients"][..., 0], state["coefficients"][..., 1]
    )
    cell_count = math.prod(shape)
    for mode_number, (positive, negative) in enumerate(_mode_slots(law, shape)):
        torch.testing.assert_close(
            spectrum[(slice(None), slice(None), *positive)],
            cell_count * coefficients[:, mode_number],
            atol=2.0e-10,
            rtol=2.0e-13,
        )
        torch.testing.assert_close(
            spectrum[(slice(None), slice(None), *negative)],
            cell_count * coefficients[:, mode_number].conj(),
            atol=2.0e-10,
            rtol=2.0e-13,
        )


@pytest.mark.property
@given(state=st_k.flow_states(min_side=5, max_side=6))
@settings(max_examples=8)
def test_nonuniform_carrier_has_zero_global_conservative_force(
    state: st_k.FlowState,
) -> None:
    """The force integrates to zero for any density carrier, in 2D and 3D."""
    law = _law(state.shape)
    fields = {"density": state.density, "velocity": state.velocity}

    sources, _ = _evaluate(law, fields)

    force = sources["momentum"]
    assert force.shape == state.velocity.shape
    torch.testing.assert_close(
        force.sum(dim=tuple(range(2, force.ndim))),
        torch.zeros((2, len(state.shape)), dtype=torch.float64),
        atol=3.0e-13,
        rtol=0.0,
    )


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_output_and_state_follow_input_dtype_and_shape(precision: str) -> None:
    dtype = torch.float32 if precision == "float32" else torch.float64
    shape = (5, 6, 7)
    law = _law(shape, precision=precision)
    fields = momentum_fields(shape, dtype=dtype)

    sources, state = _evaluate(law, fields)

    assert sources["momentum"].shape == fields["velocity"].shape
    assert sources["momentum"].dtype == dtype
    assert state is not None
    assert state["coefficients"].shape[:1] == (2,)
    assert state["coefficients"].shape[2:] == (3, 2)
    assert state["coefficients"].dtype == dtype


# --------------------------- the state it carries ---------------------------- #


def test_accepted_step_state_is_retry_pure_and_dt_zero_does_not_advance() -> None:
    shape = (5, 7, 9)
    fields = momentum_fields(shape)
    law = _law(shape, seed=101)
    initial_sources, state_n = _evaluate(law, fields, dt=0.0, step=12)
    assert state_n is not None
    assert state_n["step"] == 12

    snapshot = copy.deepcopy(state_n)
    zero_sources, zero_state = _evaluate(law, fields, dt=0.0, step=12, state=state_n)
    trial_sources, state_next = _evaluate(law, fields, dt=0.125, step=12, state=state_n)
    retry_sources, retry_state = _evaluate(
        law, fields, dt=0.125, step=12, state=state_n
    )

    _assert_state_equal(state_n, snapshot)
    _assert_state_equal(present(zero_state), state_n)
    _assert_state_equal(present(retry_state), present(state_next))
    assert present(state_next)["step"] == 13
    assert not torch.equal(present(state_next)["coefficients"], state_n["coefficients"])
    assert torch.equal(zero_sources["momentum"], initial_sources["momentum"])
    assert torch.equal(trial_sources["momentum"], initial_sources["momentum"])
    assert torch.equal(retry_sources["momentum"], trial_sources["momentum"])
    next_sources, _ = _evaluate(law, fields, dt=0.0, step=13, state=state_next)
    assert not torch.equal(next_sources["momentum"], trial_sources["momentum"])


def test_another_seed_draws_another_trajectory() -> None:
    shape = (5, 7, 9)
    fields = momentum_fields(shape)
    _, state = _evaluate(_law(shape, seed=101), fields, step=12)
    other_sources, other_state = _evaluate(_law(shape, seed=102), fields, step=12)
    sources, _ = _evaluate(_law(shape, seed=101), fields, step=12)

    assert other_state is not None and state is not None
    assert not torch.equal(other_state["coefficients"], state["coefficients"])
    assert not torch.equal(other_sources["momentum"], sources["momentum"])


def _corrupted(state: State, how: str, law: Law) -> State:
    bad = copy.deepcopy(state)
    if how == "settings-missing":
        bad.pop("settings")
    elif how == "settings-mismatch":
        present(bad["settings"])["seed"] += 1
    elif how == "non-finite":
        bad["coefficients"][0, 0, 0, 0] = torch.nan
    elif how == "longitudinal":
        bad["coefficients"][0, 0, :, 0] = law.wavevectors[0]
    elif how == "tensor-step":
        bad["step"] = torch.tensor(state["step"])
    elif how == "wrong-shape":
        bad["coefficients"] = bad["coefficients"][:, :-1]
    return bad


@pytest.mark.parametrize(
    ("how", "message"),
    [
        ("settings-missing", "must contain coefficients, settings, and step"),
        ("settings-mismatch", "checkpoint settings do not match"),
        ("tensor-step", "step must be a nonnegative integer"),
        ("wrong-shape", "wrong shape, dtype, or device"),
        ("non-finite", "coefficients must be finite"),
        ("longitudinal", "coefficients must be solenoidal"),
    ],
)
def test_a_checkpointed_carry_must_be_complete_finite_matching_and_solenoidal(
    how: str, message: str
) -> None:
    shape, step = (5, 7, 9), 14
    law = _law(shape, fresh=True)
    _, state = _evaluate(law, momentum_fields(shape), dt=0.0, step=step)
    assert state is not None

    bad = {"carry": _corrupted(state, how, law)}
    with pytest.raises(ValueError, match=message):
        law.load_checkpoint_state(bad)
    assert law.carry is None

    law.load_checkpoint_state({"carry": state})
    assert law.carry is state


def test_advancing_without_a_state_is_refused() -> None:
    shape = (5, 7, 9)
    with pytest.raises(ValueError, match="state is missing"):
        _evaluate(_law(shape), momentum_fields(shape), dt=0.1, step=14, state=None)


def test_state_belonging_to_another_step_is_refused() -> None:
    """
    A stale checkpoint is not advanced as if it were current: the OU innovation is keyed
    by the accepted step, so replaying step n state at step m would draw the wrong one.
    """
    shape = (8, 8, 8)
    law = _law(shape)
    fields = momentum_fields(shape)
    _, state = law.calculate_sources(fields, dt=0.0, step=0, state=None)

    with pytest.raises(ValueError, match="state is for step"):
        law.calculate_sources(fields, dt=1.0, step=3, state=state)


def test_the_transition_adds_the_accepted_steps_own_innovation() -> None:
    """
    ``c' = exp(-dt/tau) c + sqrt(var (1 - exp(-2 dt/tau))) xi``: the unit innovation
    ``xi`` recovered from a step is the same whatever ``dt`` took it, differs from the
    next step's, and is transverse to the wavevectors.
    """
    shape, step = (5, 7, 9), 19
    law = _law(shape, seed=908)
    fields = momentum_fields(shape)
    _, state = _evaluate(law, fields, dt=0.0, step=step)
    assert state is not None
    tau, variance = law.config.correlation_time, law.config.variance

    def innovation(dt: float, at: int) -> torch.Tensor:
        _, from_state = _evaluate(law, fields, dt=0.0, step=at)
        _, following = _evaluate(law, fields, dt=dt, step=at, state=from_state)
        assert following is not None and from_state is not None
        decay = math.exp(-dt / tau)
        scale = math.sqrt(variance * -math.expm1(-2 * dt / tau))
        assert following["step"] == at + 1
        return (following["coefficients"] - decay * from_state["coefficients"]) / scale

    xi = innovation(0.23, step)
    torch.testing.assert_close(xi, innovation(0.05, step), atol=1e-12, rtol=1e-12)
    assert not torch.allclose(xi, innovation(0.23, step + 1))
    transverse = (xi * law.wavevectors.to(xi)[None, :, :, None]).sum(dim=2)
    torch.testing.assert_close(
        transverse, torch.zeros_like(transverse), atol=1e-12, rtol=0.0
    )


def test_stationary_ou_variance_and_one_step_lag_are_statistically_correct() -> None:
    """
    Seeded: the coefficient variance sits at its stationary value ``variance (D-1)/D``
    before and after a step, and the one-step lag correlation is ``exp(-dt/tau)``.
    """
    batch_size, dimension, step, dt = 2048, 3, 41, 0.21
    law = _law((8, 8, 8), seed=712)
    fields = momentum_fields((8, 8, 8), batch=batch_size)
    _, state = _evaluate(law, fields, dt=0.0, step=step)
    assert state is not None
    _, next_state = _evaluate(law, fields, dt=dt, step=step, state=state)
    assert next_state is not None

    current, following = state["coefficients"], next_state["coefficients"]
    expected_variance = law.config.variance * (dimension - 1) / dimension
    expected_lag = math.exp(-dt / law.config.correlation_time)
    observed_lag = float((current * following).sum() / current.square().sum())

    assert float(current.square().mean()) == pytest.approx(expected_variance, rel=0.025)
    assert float(following.square().mean()) == pytest.approx(
        expected_variance, rel=0.025
    )
    assert observed_lag == pytest.approx(expected_lag, abs=0.012)


def test_rng_distinguishes_integer_steps_above_float_exactness() -> None:
    shape = (5, 5)
    law = _law(shape, seed=99)
    fields = momentum_fields(shape)
    first_step = 2**53

    _, first = _evaluate(law, fields, step=first_step)
    _, second = _evaluate(law, fields, step=first_step + 1)

    assert present(first)["step"] == first_step
    assert present(second)["step"] == first_step + 1
    assert not torch.equal(
        present(first)["coefficients"], present(second)["coefficients"]
    )


def test_step_coercion_accepts_scalar_integer_tensors() -> None:
    shape = (5, 5)
    law = _law(shape)
    fields = momentum_fields(shape)

    _, state = _evaluate(law, fields, step=torch.tensor(7, dtype=torch.int64))
    assert present(state)["step"] == 7
    with pytest.raises(ValueError, match="samples of a batch must share"):
        _evaluate(law, fields, step=torch.tensor([7, 8], dtype=torch.int64))
    for invalid in (torch.tensor(7.0), torch.tensor(True)):
        with pytest.raises(ValueError, match="integer dtype"):
            _evaluate(law, fields, step=invalid)
    with pytest.raises(ValueError, match="nonnegative integer"):
        _evaluate(law, fields, step=torch.tensor(-1))


def test_the_half_step_is_the_force_update_without_state_advance() -> None:
    shape = (7, 9)
    law = _law(shape)
    fields = momentum_fields(shape)
    _, state = _evaluate(law, fields, dt=0.0, step=8)
    assert state is not None
    law.carry = state
    snapshot = copy.deepcopy(state)

    velocity = half_step_velocity(law, fields, step=8)
    sources, _ = _evaluate(law, fields, dt=0.0, step=8, state=state)

    expected = fields["velocity"] + sources["momentum"] / (2 * fields["density"])
    torch.testing.assert_close(velocity, expected, atol=2.0e-14, rtol=1.0e-14)
    assert law.carry is not None
    _assert_state_equal(law.carry, snapshot)
    repeated = half_step_velocity(law, fields, step=8)
    assert torch.equal(velocity, repeated)


# --------------------------- sharded reconstruction -------------------------- #


def test_local_reconstructions_and_reduction_inputs_match_serial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two ranks' windows of a decomposed grid carry the serial state, reconstruct the
    serial field on their own cells, and hand the reduction the pieces of the serial
    sums of ``(rho a, rho)`` (one reduction per evaluation)."""
    global_shape, split = (6, 6, 10), 5
    fields = momentum_fields(global_shape)
    serial = _law(global_shape)
    serial_sources, serial_state = _evaluate(serial, fields, step=6)
    assert serial_state is not None
    serial_field = serial.reconstruct(serial_state["coefficients"])

    recorded: list[torch.Tensor] = []
    with single_rank_process_group():
        calls = spy_on_all_reduce(monkeypatch)
        for rank in range(2):
            domain = sharded_domain(
                global_shape, mesh_shape=(1, 1, 2), halo_width=0, rank=rank
            )
            local = forcing_law(
                RANDOM_MODES,
                grid=global_shape,
                domain=domain,
                kind=RandomModesForcingTerm,
            )
            assert isinstance(local, RandomModesForcingTerm)
            window = (
                slice(None),
                slice(None),
                slice(None),
                slice(None),
                slice(rank * split, (rank + 1) * split),
            )
            local_fields = {name: value[window] for name, value in fields.items()}
            _, state = _evaluate(local, local_fields, step=6)
            assert state is not None
            _assert_state_equal(state, serial_state)
            torch.testing.assert_close(
                local.reconstruct(state["coefficients"]),
                serial_field[window],
                atol=3.0e-12,
                rtol=3.0e-12,
            )
            recorded.append(calls[-1])

    assert len(calls) == 2
    density, velocity = fields["density"], fields["velocity"]
    axes = (2, 3, 4)
    serial_packed = torch.cat(
        ((density * serial_field).sum(dim=axes), density.sum(dim=axes)), dim=1
    )
    torch.testing.assert_close(recorded[0] + recorded[1], serial_packed)
    assert serial_sources["momentum"].shape == velocity.shape
