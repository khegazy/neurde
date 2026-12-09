# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The linear forcing law (neurde/forcing/laws/linear.py), as a real solver
builds it: force, half-force velocity, solenoidal projection, rate policies and the
sharded-domain reductions.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from neurde.forcing.law import ForcingLaw
from neurde.forcing.laws.linear import LinearForcingTerm
from neurde.simulation.access import kinetic_solver_of
from neurde.utils.tensor import default_dtype
from tests.support import strategies as st_k
from tests.support.assertions import ATOL, RTOL, narrow
from tests.support.cases import compose_case
from tests.support.contexts import sharded_domain
from tests.support.externals import single_rank_process_group, spy_on_all_reduce
from tests.support.forcing import (
    LINEAR,
    favre_mean,
    forcing_law,
    forcing_solver,
    half_step_velocity,
    momentum_fields,
)
from tests.support.solvers import build_finite_volume, solver_for


def _dilatational_fraction(force: torch.Tensor) -> float:
    """
    The share of *force*'s spectral energy that is longitudinal (``|k . f|^2 / |k|^2``).

    Wavenumbers are integer indices in an explicit float64, so neither the solver's
    precision nor the ambient default dtype leaks into the measurement.
    """
    axes = tuple(range(2, force.ndim))
    transformed = torch.fft.fftn(force, dim=axes)
    frequencies = []
    for size in force.shape[2:]:
        index = torch.arange(size, dtype=torch.float64)
        frequencies.append(
            2
            * math.pi
            * torch.where(index >= (size + 1) // 2, index - size, index)
            / size
        )
    grids = torch.meshgrid(*frequencies, indexing="ij")
    divergence = torch.stack(
        [1j * grids[axis] * transformed[:, axis] for axis in range(len(grids))]
    ).sum(dim=0)
    squared = torch.stack([component**2 for component in grids]).sum(dim=0)
    longitudinal = torch.where(
        squared > 0, divergence.abs() ** 2 / squared, torch.zeros_like(squared)
    ).sum()
    return float(longitudinal / (transformed.abs() ** 2).sum())


def _force(law: ForcingLaw[Any], fields: dict[str, torch.Tensor]) -> torch.Tensor:
    sources, _ = law.calculate_sources(fields, dt=1.0, step=0, state=None)
    return sources["momentum"]


# ------------------------------- the force ----------------------------------- #


def test_linear_term_returns_one_named_momentum_source() -> None:
    law = forcing_law("{type: linear, rate: 0.25}", grid=(3, 4), kind=LinearForcingTerm)
    fields = momentum_fields((3, 4))

    sources, state = law.calculate_sources(fields, dt=1.0, step=0, state=None)

    assert set(sources) == {"momentum"}
    assert sources["momentum"].shape == fields["velocity"].shape
    assert state is None


@pytest.mark.property
@given(state=st_k.flow_states())
@settings(max_examples=10)
def test_linear_force_conserves_global_momentum_and_adds_energy(
    state: st_k.FlowState,
) -> None:
    """
    The force ``rate * rho * (u - <u>)`` adds no net momentum and never removes kinetic
    energy, on any state, in two and in three spatial dimensions.
    """
    law = forcing_law(LINEAR, grid=(4,) * len(state.shape), kind=LinearForcingTerm)

    force = _force(law, {"density": state.density, "velocity": state.velocity})

    axes = tuple(range(2, force.ndim))
    momentum_input = force.sum(dim=axes)
    energy_input = (state.velocity * force).sum(dim=(1, *axes))
    torch.testing.assert_close(
        momentum_input, torch.zeros_like(momentum_input), atol=2.0e-13, rtol=0.0
    )
    assert torch.all(energy_input > 0.0)


def test_linear_shallow_water_force_uses_depth_as_momentum_carrier() -> None:
    law = narrow(
        solver_for(
            "testing/minimal_swe",
            "+case.physics.forcing_term={type: linear, rate: 0.3}",
        ).forcing_term,
        LinearForcingTerm,
    )
    fields = momentum_fields((4, 5), carrier_name="height")

    sources, _ = law.calculate_sources(fields, dt=1.0, step=0, state=None)

    force = sources["momentum"]
    expected = (
        fields["height"]
        * 0.3
        * (fields["velocity"] - favre_mean(fields["height"], fields["velocity"]))
    )
    torch.testing.assert_close(force, expected)
    torch.testing.assert_close(
        force.sum(dim=(2, 3)),
        torch.zeros_like(force.sum(dim=(2, 3))),
        rtol=0.0,
        atol=2.0e-13,
    )


@pytest.mark.property
@given(state=st_k.flow_states(max_side=4))
@settings(max_examples=10)
def test_velocity_correction_satisfies_exact_half_force_relation(
    state: st_k.FlowState,
) -> None:
    """
    The corrected velocity solves ``u* = u + F(u*) / (2 rho)`` (the LBM's unit step) in
    closed form: ``u* = (u - rate <u> / 2) / (1 - rate / 2)``.
    """
    rate = 0.4
    law = forcing_law(
        "{type: linear, rate: 0.4}",
        grid=(4,) * len(state.shape),
        kind=LinearForcingTerm,
    )
    raw = {"density": state.density, "velocity": state.velocity}

    corrected = half_step_velocity(law, raw, step=12)
    sources, _ = law.calculate_sources(
        {"density": state.density, "velocity": corrected},
        dt=1.0,
        step=12,
        state=None,
    )

    expected = (
        state.velocity - 0.5 * rate * favre_mean(state.density, state.velocity)
    ) / (1.0 - 0.5 * rate)
    torch.testing.assert_close(corrected, expected, atol=2.0e-14, rtol=1.0e-14)
    torch.testing.assert_close(
        corrected,
        state.velocity + sources["momentum"] / (2.0 * state.density),
        atol=2.0e-14,
        rtol=1.0e-14,
    )


def test_a_linear_law_splits_its_force_at_the_rate_it_follows_the_velocity() -> None:
    """``F(u) = F0 + rho K u`` with ``K`` the drive's rate: the half step solves for the
    velocity it is taken at."""
    rate = 0.4
    law = forcing_law(
        f"{{type: linear, rate: {rate}}}", grid=(4, 5), kind=LinearForcingTerm
    )
    fields = momentum_fields((4, 5))

    source = law.half_step_source(fields, step=0)

    assert (
        source is not None and source.force is not None and source.response is not None
    )
    torch.testing.assert_close(
        source.response,
        rate
        * torch.eye(2, dtype=torch.float64)
        .reshape(1, 2, 2, 1, 1)
        .expand(2, 2, 2, 4, 5),
    )
    density, velocity = fields["density"], fields["velocity"]
    # The force is the drive of the fluctuation about the mean taken where it was stated:
    # F0 = -rho rate <u>, and F0 + rho K u is the law's own force at that velocity.
    torch.testing.assert_close(
        source.force, -density * rate * favre_mean(density, velocity)
    )
    sources, _ = law.calculate_sources(fields, dt=1.0, step=0, state=None)
    torch.testing.assert_close(
        source.force + density * rate * velocity, sources["momentum"]
    )


def test_a_solenoidal_drive_follows_the_velocity_at_its_rate() -> None:
    """The projected drive has the response of the rate, as the unprojected one does."""
    rate = 0.01
    law = forcing_law(
        f"{{type: linear, rate: {rate!r}, solenoidal: true}}",
        grid=(4, 4, 4),
        kind=LinearForcingTerm,
    )
    fields = momentum_fields((4, 4, 4))
    density, velocity = fields["density"], fields["velocity"]

    source = law.half_step_source(fields, step=0)

    assert source is not None and source.response is not None
    assert source.force is not None
    torch.testing.assert_close(
        source.response[:, 0, 0], torch.full_like(velocity[:, 0], rate)
    )
    sources, _ = law.calculate_sources(fields, dt=1.0, step=0, state=None)
    torch.testing.assert_close(
        source.force + density * rate * velocity, sources["momentum"]
    )


# --------------------------- construction limits ----------------------------- #


def test_linear_rate_bound_belongs_to_lbm_application() -> None:
    """The LBM half-force step is implicit in ``1 - dt rate / 2``, so the build refuses
    a rate at 2."""
    with pytest.raises(ValueError, match=r"1 - dt \* rate / 2"):
        forcing_law(
            f"{{type: linear, rate: {2.0 - 1.0e-15!r}}}",
            grid=(3, 4),
            kind=LinearForcingTerm,
        )


def test_linear_continuum_law_allows_rate_above_lbm_bound() -> None:
    """The continuum (finite-volume solver) solver has no such bound: the same rate builds there."""
    run_cfg = compose_case(
        "testing/finite_volume_raw_sod",
        ["+case.physics.forcing_term={type: linear, rate: 2.5}"],
    )
    law = kinetic_solver_of(build_finite_volume(run_cfg)).forcing_term

    assert isinstance(law, LinearForcingTerm)
    torch.testing.assert_close(law.rate, torch.tensor(2.5, dtype=torch.float64))
    law.validate_time_step(0.5)


def test_a_solenoidal_law_takes_a_rate_that_the_explicit_half_step_refused() -> None:
    """The half step of the projected drive is solved, so it needs no bound on the rate
    beyond the one of the unprojected drive, ``1 - dt rate / 2 > 0``."""
    law = forcing_law(
        "{type: linear, rate: 0.3, solenoidal: true}",
        grid=(8, 8, 8),
        kind=LinearForcingTerm,
    )
    law.validate_time_step(1.0)
    with pytest.raises(ValueError, match=r"1 - dt \* rate / 2"):
        forcing_law(
            f"{{type: linear, rate: {2.0 - 1.0e-15!r}, solenoidal: true}}",
            grid=(8, 8, 8),
            kind=LinearForcingTerm,
        )


# ------------------------------ solenoidal ----------------------------------- #


@pytest.mark.property
@pytest.mark.parametrize("size", [8, 16, 33])
@pytest.mark.parametrize("dimension", [2, 3])
@given(seed=st_k.seeds())
@settings(max_examples=3)
def test_solenoidal_projection_removes_the_force_divergence(
    size: int, dimension: int, seed: int
) -> None:
    """A projected force is divergence free to machine precision, keeps zero net force
    and is a fixed point of the projection, on odd and even grids alike (an even grid
    stores its Nyquist mode at ``-size/2``, which the projection must drop and an odd
    grid does not have)."""
    grid = (size,) * dimension
    law = forcing_law(
        "{type: linear, rate: 1.0e-3, solenoidal: true}",
        grid=grid,
        kind=LinearForcingTerm,
    )
    generator = torch.Generator().manual_seed(seed)
    fields = {
        "density": 1.0 + 0.02 * torch.randn(2, 1, *grid, generator=generator).double(),
        "velocity": 0.03
        * torch.randn(2, dimension, *grid, generator=generator).double(),
    }

    force = _force(law, fields)

    assert _dilatational_fraction(force) < 1.0e-25
    assert float(force.sum(dim=tuple(range(2, force.ndim))).abs().max()) < 1.0e-14
    torch.testing.assert_close(law.project_solenoidal(force), force, atol=1e-18, rtol=0)


def test_unprojected_force_is_not_divergence_free() -> None:
    """The negative control of the projection test: without it the force carries
    divergence, so a pass above is the projection's doing."""
    law = forcing_law(
        "{type: linear, rate: 1.0e-3}", grid=(16, 16, 16), kind=LinearForcingTerm
    )
    generator = torch.Generator().manual_seed(0)
    fields = {
        "density": 1.0
        + 0.02 * torch.randn(2, 1, 16, 16, 16, generator=generator).double(),
        "velocity": 0.03 * torch.randn(2, 3, 16, 16, 16, generator=generator).double(),
    }

    assert _dilatational_fraction(_force(law, fields)) > 1.0e-6


@pytest.mark.parametrize("grid", [(8, 8, 8), (16, 8, 8)])
def test_solenoidal_projection_follows_the_solver_grid(grid: tuple[int, ...]) -> None:
    """The projector is the one of the grid the solver was built on (an anisotropic grid
    included): a field of that shape is left divergence free, one of another shape is
    refused."""
    law = forcing_law(
        "{type: linear, rate: 1.0e-3, solenoidal: true}",
        grid=grid,
        kind=LinearForcingTerm,
    )
    generator = torch.Generator().manual_seed(1)
    force = torch.randn(1, 3, *grid, generator=generator).double()

    assert _dilatational_fraction(law.project_solenoidal(force)) < 1.0e-25
    wrong = torch.randn(1, 3, 4, 4, 4, generator=generator).double()
    with pytest.raises(RuntimeError):
        law.project_solenoidal(wrong)


def test_solenoidal_spatial_update_is_stable_on_an_undecomposed_domain() -> None:
    """Refreshing the spectral buffers on a whole domain changes nothing."""
    law = forcing_law(
        "{type: linear, rate: 1.0e-3, solenoidal: true}",
        grid=(8, 8, 8),
        fresh=True,
        kind=LinearForcingTerm,
    )
    force = torch.randn(
        1, 3, 8, 8, 8, generator=torch.Generator().manual_seed(2)
    ).double()
    before = law.project_solenoidal(force)

    law.spatial_update()

    assert not law.context.layout.enabled
    torch.testing.assert_close(
        law.project_solenoidal(force), before, rtol=RTOL, atol=ATOL
    )


def test_unprojected_law_needs_no_spectral_setup() -> None:
    """An unprojected law works on a grid no FFT could be set up for."""
    law = forcing_law(
        "{type: linear, rate: 1.0e-3}", grid=(5, 7), fresh=True, kind=LinearForcingTerm
    )
    law.spatial_update()
    fields = momentum_fields((5, 7))

    force = _force(law, fields)

    torch.testing.assert_close(
        force.sum(dim=(2, 3)),
        torch.zeros(2, 2, dtype=torch.float64),
        atol=2e-13,
        rtol=0,
    )


@pytest.mark.parametrize("rate", [1.0e-2, 0.3])
def test_the_projected_half_step_solves_the_half_force_identity(rate: float) -> None:
    """
    The corrected velocity satisfies ``u* = u + F(u*) / (2 rho)`` with the projection.

    The projector is idempotent and the rate is the same in every cell, so the response
    ``K = rate`` gives the exact solve for any carrier. The carrier here runs over
    0.71..1.39, and the rate is 30 times the bound that the explicit half step had.
    """
    size = 8
    law = forcing_law(
        f"{{type: linear, rate: {rate!r}, solenoidal: true}}",
        grid=(size,) * 3,
        kind=LinearForcingTerm,
    )
    raw = momentum_fields((size,) * 3)

    corrected = half_step_velocity(law, raw)
    force, _ = law.calculate_sources(
        {"density": raw["density"], "velocity": corrected}, dt=1.0, step=0, state=None
    )

    torch.testing.assert_close(
        corrected,
        raw["velocity"] + force["momentum"] / (2.0 * raw["density"]),
        atol=1e-13,
        rtol=1e-13,
    )
    assert _dilatational_fraction(force["momentum"]) < 1.0e-25


def test_a_projected_bassenne_half_step_takes_the_rate_of_the_state_it_reads() -> None:
    """A projected Bassenne half step solves the rate of the state that it reads."""
    size = 8
    law = forcing_law(
        "{type: linear, rate: 0.01, solenoidal: true, rate_policy: bassenne, "
        "target_u_rms: 0.2}",
        grid=(size,) * 3,
        kind=LinearForcingTerm,
    )
    raw = momentum_fields((size,) * 3, batch=1)
    response = law.acceleration_response(raw)
    assert response is not None
    rate = response[:, :1, 0]
    assert bool((rate > 2 * 1.0e-2).all()), "the rate is above the old explicit bound"

    corrected = half_step_velocity(law, raw)
    force, _ = law.calculate_sources(raw, dt=1.0, step=0, state=None)

    torch.testing.assert_close(
        corrected,
        raw["velocity"] + force["momentum"] / (2.0 * raw["density"] * (1 - rate / 2)),
        atol=1e-13,
        rtol=1e-13,
    )


@pytest.mark.parametrize("precision_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("ambient", [torch.float32, torch.float64])
@pytest.mark.parametrize("grid", [(64, 64), (98, 8), (98, 98)])
def test_nyquist_plane_is_dropped_whatever_the_ambient_default_dtype(
    grid: tuple[int, ...], ambient: torch.dtype, precision_dtype: torch.dtype
) -> None:
    """
    The projection drops the Nyquist plane whatever the process-wide default dtype.

    ``fftfreq(size, d=1/size)`` is exact only when ``1/size`` is representable: for
    size 98 in float64 the Nyquist entry is -49.000000000000014, so identifying it by
    float equality drops nothing and the projected force keeps an O(1) divergence,
    silently, on some grids only. Powers of two are exact in either dtype, which is
    why they cannot detect it.
    """
    precision = "float32" if precision_dtype == torch.float32 else "float64"
    with default_dtype(ambient):
        law = forcing_law(
            "{type: linear, rate: 1.0e-3, solenoidal: true}",
            grid=grid,
            precision=precision,
            fresh=True,
            kind=LinearForcingTerm,
        )
        generator = torch.Generator().manual_seed(0)
        fields = {
            "density": (1.0 + 0.02 * torch.randn(1, 1, *grid, generator=generator)).to(
                precision_dtype
            ),
            "velocity": (0.03 * torch.randn(1, 2, *grid, generator=generator)).to(
                precision_dtype
            ),
        }
        force = _force(law, fields)

    tolerance = 1.0e-25 if precision_dtype == torch.float64 else 1.0e-9
    assert _dilatational_fraction(force.double()) < tolerance


# ---------------------------- rate policies ---------------------------------- #


def test_k_feedback_scales_rate_with_kinetic_energy_deficit() -> None:
    """The force is the constant-rate force at ``rate * target_K / K`` of the state."""
    target_k = 0.0015
    law = forcing_law(
        "{type: linear, rate: 0.2, rate_policy: k_feedback, "
        f"target_kinetic_energy: {target_k}}}",
        kind=LinearForcingTerm,
    )
    carrier = torch.ones(1, 1, 8, 8, dtype=torch.float64)
    velocity = (
        0.05
        * torch.randn(1, 2, 8, 8, generator=torch.Generator().manual_seed(3)).double()
    )

    force = _force(law, {"density": carrier, "velocity": velocity})

    fluctuation = velocity - favre_mean(carrier, velocity)
    kinetic_energy = 0.5 * (fluctuation**2).sum(dim=1).mean()
    torch.testing.assert_close(
        force, carrier * 0.2 * (target_k / kinetic_energy) * fluctuation
    )


def _bassenne_state(
    law: LinearForcingTerm, amplitude_x: float, amplitude_y: float
) -> dict[str, torch.Tensor]:
    """A single-mode state: ``u_x = a sin(kx)``, ``u_y = b cos(ky)`` on the law's 8^2 grid."""
    coords = 2.0 * math.pi * torch.arange(8, dtype=torch.float64) / 8
    grid_x, grid_y = torch.meshgrid(coords, coords, indexing="ij")
    velocity = torch.zeros(1, 2, 8, 8, dtype=torch.float64)
    velocity[:, 0] = amplitude_x * torch.sin(grid_x)
    velocity[:, 1] = amplitude_y * torch.cos(grid_y)
    return {
        "density": torch.ones(1, 1, 8, 8, dtype=torch.float64),
        "velocity": velocity,
    }


@pytest.mark.parametrize(
    ("policy", "amplitudes"),
    [("bassenne", (0.04, 0.0)), ("component_bassenne", (0.04, 0.02))],
)
def test_bassenne_rate_matches_controller_formula(
    policy: str, amplitudes: tuple[float, float]
) -> None:
    """
    The force is ``rho * rate * u'`` at the Bassenne controller's rate,
    ``(eps - G (K - K*) / t_inf) / (2 K)``, with ``K`` the total (or per-component)
    kinetic energy and ``eps = 2 nu <S:S>``: closed form on a single Fourier mode,
    where ``<S:S>`` is known exactly.
    """
    gain, t_inf, target = 6.7, 2.0, 0.0015
    solver = forcing_solver(
        f"{{type: linear, rate: 0.2, rate_policy: {policy}, "
        f"target_kinetic_energy: {target}, gain: {gain}, integral_time: {t_inf}}}"
    )
    law = kinetic_solver_of(solver).forcing_term
    assert isinstance(law, LinearForcingTerm)
    physics = kinetic_solver_of(solver).physics
    assert physics is not None and physics.kinematic_viscosity_lattice is not None
    nu = float(physics.kinematic_viscosity_lattice)
    k = 2.0 * math.pi / 8
    a, b = amplitudes
    fields = _bassenne_state(law, a, b)

    force = _force(law, fields)

    dissipation = nu * (a**2 + b**2) * k**2
    variance = torch.tensor([a**2 / 2, b**2 / 2], dtype=torch.float64)
    if policy == "bassenne":
        kinetic_energy = 0.5 * float(variance.sum())
        rates = torch.full(
            (2,),
            (dissipation - gain * (kinetic_energy - target) / t_inf)
            / (2 * kinetic_energy),
            dtype=torch.float64,
        )
    else:
        component_k = variance  # 0.5 * D * var, D = 2
        rates = (dissipation - gain * (component_k - target) / t_inf) / (
            2 * component_k
        )
    expected = rates.reshape(1, 2, 1, 1) * fields["velocity"]
    torch.testing.assert_close(force, expected, rtol=1e-9, atol=1e-14)
    if policy == "component_bassenne":
        assert not torch.isclose(rates[0], rates[1])


@pytest.mark.parametrize("policy", ["bassenne", "component_bassenne"])
def test_a_bassenne_rate_is_set_by_each_member_of_the_batch(policy: str) -> None:
    """The controller reads the energy and the dissipation of one member at a time."""
    size = 8
    law = forcing_law(
        f"{{type: linear, rate: 0.01, rate_policy: {policy}, target_u_rms: 0.2}}",
        grid=(size,) * 3,
        kind=LinearForcingTerm,
    )
    batch = momentum_fields((size,) * 3, batch=2)
    batch["velocity"][1] *= 0.5

    together = law.acceleration_response(batch)
    assert together is not None
    for member in range(2):
        alone = law.acceleration_response(
            {name: value[member : member + 1] for name, value in batch.items()}
        )
        assert alone is not None
        torch.testing.assert_close(together[member : member + 1], alone)
    rates = together.diagonal(dim1=1, dim2=2)
    assert bool((rates > 1.0e-3).all()), "the rate sits at its floor"
    assert not torch.allclose(together[0], together[1])


# --------------------------- sharded domains --------------------------------- #


def test_owned_slices_exclude_poisoned_halos_from_favre_mean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    On a decomposed domain the carrier-weighted mean runs over owned cells only: NaN in
    the halo layers reaches neither the mean nor the owned force.
    """
    with single_rank_process_group():
        domain = sharded_domain((8, 8, 8), mesh_shape=(1, 1, 2), halo_width=(0, 0, 1))
        law = forcing_law(
            "{type: linear, rate: 0.2}",
            grid=(8, 8, 8),
            domain=domain,
            kind=LinearForcingTerm,
        )
        owned = (slice(None), slice(None), slice(None), slice(None), slice(1, -1))
        owned_fields = momentum_fields((8, 8, 4))
        density = torch.full((2, 1, 8, 8, 6), torch.nan, dtype=torch.float64)
        velocity = torch.full((2, 3, 8, 8, 6), torch.nan, dtype=torch.float64)
        density[owned] = owned_fields["density"]
        velocity[owned] = owned_fields["velocity"]

        force = _force(law, {"density": density, "velocity": velocity})

    owned_force = force[owned]
    expected = (
        0.2
        * owned_fields["density"]
        * (
            owned_fields["velocity"]
            - favre_mean(owned_fields["density"], owned_fields["velocity"])
        )
    )
    assert torch.isfinite(owned_force).all()
    torch.testing.assert_close(owned_force, expected)


def test_packed_reducer_is_called_once_and_keeps_batches_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One all-reduce carries every batch's ``(sum rho u, sum rho)`` as its own row."""
    with single_rank_process_group():
        domain = sharded_domain((8, 8, 8), mesh_shape=(1, 1, 2), halo_width=0)
        law = forcing_law(
            "{type: linear, rate: 0.25}",
            grid=(8, 8, 8),
            domain=domain,
            kind=LinearForcingTerm,
        )
        fields = momentum_fields((8, 8, 4))
        calls = spy_on_all_reduce(monkeypatch)

        force = _force(law, fields)

    density, velocity = fields["density"], fields["velocity"]
    axes = (2, 3, 4)
    expected_packed = torch.cat(
        ((density * velocity).sum(dim=axes), density.sum(dim=axes)), dim=1
    )
    assert len(calls) == 1
    assert calls[0].shape == (2, 4)
    torch.testing.assert_close(calls[0], expected_packed)
    torch.testing.assert_close(
        force, 0.25 * density * (velocity - favre_mean(density, velocity))
    )


def test_solenoidal_projection_is_rejected_on_a_decomposed_domain() -> None:
    """The projection needs a global transform, which a sharded run cannot do."""
    with single_rank_process_group():
        domain = sharded_domain((8, 8, 8), mesh_shape=(1, 1, 2))
        with pytest.raises(NotImplementedError, match="decomposed domain"):
            forcing_law(
                "{type: linear, rate: 1.0e-3, solenoidal: true}",
                grid=(8, 8, 8),
                domain=domain,
                kind=LinearForcingTerm,
            )
