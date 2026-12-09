# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Locally one-dimensional inviscid (LODI / CBC) relations
(`...boundaries.domain.lodi`): wave amplitudes, how the incoming ones are set, and the
time derivatives they give.
"""

from __future__ import annotations

import pytest
import torch
from neurde.solver.lbm.boundaries.domain.lodi import (
    LodiState,
    NormalGradients,
    TransverseTerms,
    ViscousTerms,
    WaveAmplitudes,
    acoustic_speed,
    cbc_rhs,
    lodi_rhs,
    modulate_incoming,
    relax_rate,
    rk4_advance_state,
    transverse_euler,
    viscous_rhs_fd,
    wave_amplitudes,
)


def _amps(*vals: float) -> WaveAmplitudes:
    return WaveAmplitudes(*(torch.ones(1) * v for v in vals))


def _state(u_n: float) -> LodiState:
    return LodiState(
        density=torch.ones(1),
        u_n=torch.tensor([u_n]),
        u_t=torch.zeros(1),
        pressure=torch.ones(1),
    )


@pytest.mark.parametrize(
    "n_out",
    [pytest.param(1.0, id="high-face"), pytest.param(-1.0, id="low-face")],
)
def test_unrelaxed_incoming_modulation_zeroes_l1_for_subsonic_outflow(
    n_out: float,
) -> None:
    """In the outward frame, with ``0 < u_n < c`` only L1 is incoming; the rest is
    kept."""
    L = modulate_incoming(
        _amps(1, 2, 3, 4), _state(0.1), c=torch.tensor([1.0]), n_out=n_out
    )

    torch.testing.assert_close(L.L1, torch.zeros(1))
    torch.testing.assert_close(L.L2, torch.ones(1) * 2)
    torch.testing.assert_close(L.L3, torch.ones(1) * 3)
    torch.testing.assert_close(L.L4, torch.ones(1) * 4)


def test_unrelaxed_incoming_modulation_keeps_entropy_and_shear_at_rest() -> None:
    """At ``u_n = 0``, L2 and L3 do not propagate and keep their interior values."""
    L = modulate_incoming(
        _amps(1, 2, 3, 4), _state(0.0), c=torch.tensor([1.0]), n_out=1.0
    )

    torch.testing.assert_close(L.L1, torch.zeros(1))
    torch.testing.assert_close(L.L2, torch.ones(1) * 2)
    torch.testing.assert_close(L.L3, torch.ones(1) * 3)
    torch.testing.assert_close(L.L4, torch.ones(1) * 4)


def test_modulate_incoming_relax_sets_l1_from_the_pressure_error() -> None:
    """Subsonic outflow: incoming ``L1 = K (p - p_inf)``; L2 to L4 as annihilate."""
    u = torch.tensor([0.1])
    c = torch.tensor([1.0])
    p = torch.tensor([1.05])
    state = LodiState(density=torch.ones(1), u_n=u, u_t=torch.zeros(1), pressure=p)
    K = relax_rate(u_n=u, c=c, sigma=0.25, length=64.0)

    L = modulate_incoming(
        _amps(1, 2, 3, 4), state, c=c, relax=True, p_inf=1.0, sigma=0.25, length=64.0
    )

    torch.testing.assert_close(L.L1, K * (p - 1.0))
    torch.testing.assert_close(L.L2, torch.ones(1) * 2)
    torch.testing.assert_close(L.L3, torch.ones(1) * 3)
    torch.testing.assert_close(L.L4, torch.ones(1) * 4)


def test_lodi_rhs_is_zero_when_all_amplitudes_are_zero() -> None:
    rho = torch.ones(2, 3)
    z = torch.zeros(2, 3)
    state = LodiState(density=rho, u_n=z, u_t=z, pressure=torch.ones_like(rho))

    rates = lodi_rhs(state, WaveAmplitudes(z, z, z, z), c=torch.ones(2, 3))

    for rate in (rates.density, rates.u_n, rates.u_t, rates.pressure):
        torch.testing.assert_close(rate, z)


def test_wave_amplitudes_of_a_uniform_field_are_zero() -> None:
    ones = torch.ones(4)
    z = torch.zeros(4)
    state = LodiState(density=ones, u_n=0.1 * ones, u_t=z, pressure=ones)
    c = acoustic_speed(ones, ones, gamma=1.4)

    L = wave_amplitudes(
        state, NormalGradients(d_rho_n=z, d_un_n=z, d_ut_n=z, d_p_n=z), c=c
    )

    for amplitude in (L.L1, L.L2, L.L3, L.L4):
        torch.testing.assert_close(amplitude, z)


@pytest.mark.parametrize("size", [2, 3], ids=["stacked-2", "stacked-3"])
def test_rk4_with_a_zero_rhs_leaves_the_state_unchanged(size: int) -> None:
    z = torch.zeros(size)
    ones = torch.ones(size)
    y0 = LodiState(density=ones, u_n=0.1 * ones, u_t=z, pressure=ones)

    def rhs(_state: LodiState) -> LodiState:
        return LodiState(density=z, u_n=z, u_t=z, pressure=z)

    out = rk4_advance_state(y0, rhs, dt=0.5)

    torch.testing.assert_close(out.density, y0.density)
    torch.testing.assert_close(out.u_n, y0.u_n)
    torch.testing.assert_close(out.u_t, y0.u_t)
    torch.testing.assert_close(out.pressure, y0.pressure)


def test_transverse_euler_terms_vanish_for_a_uniform_tangential_flow() -> None:
    ones = torch.ones(4)
    z = torch.zeros(4)
    state = LodiState(density=ones, u_n=z, u_t=0.1 * ones, pressure=ones)

    T = transverse_euler(state, d_rho_t=z, d_un_t=z, d_ut_t=z, d_p_t=z, gamma=1.4)

    for term in T.as_tuple():
        torch.testing.assert_close(term, z)


def test_cbc_is_lodi_when_the_transverse_terms_vanish() -> None:
    z = torch.zeros(3)
    state = LodiState(density=torch.ones(3), u_n=z, u_t=z, pressure=torch.ones(3))
    L = WaveAmplitudes(*(torch.ones(3) * (i + 1) for i in range(4)))
    c = torch.ones(3)

    lodi = lodi_rhs(state, L, c=c)
    cbc = cbc_rhs(
        state,
        L,
        transverse_euler(state, d_rho_t=z, d_un_t=z, d_ut_t=z, d_p_t=z, gamma=1.4),
        c=c,
    )

    torch.testing.assert_close(cbc.density, lodi.density)
    torch.testing.assert_close(cbc.u_n, lodi.u_n)
    torch.testing.assert_close(cbc.u_t, lodi.u_t)
    torch.testing.assert_close(cbc.pressure, lodi.pressure)


def test_cbc_time_derivatives_add_the_viscous_terms() -> None:
    z = torch.zeros(2)
    ones = torch.ones(2)
    state = LodiState(density=ones, u_n=z, u_t=z, pressure=ones)

    rates = cbc_rhs(
        state,
        WaveAmplitudes(z, z, z, z),
        TransverseTerms(T_rho=z, T_un=z, T_ut=z, T_p=z),
        c=ones,
        viscous=ViscousTerms(V_rho=z, V_un=ones, V_ut=z, V_p=2.0 * ones),
    )

    torch.testing.assert_close(rates.u_n, ones)
    torch.testing.assert_close(rates.pressure, 2.0 * ones)


def test_viscous_rhs_vanishes_for_a_uniform_field() -> None:
    """No Laplacian and no strain: no viscous source in any equation."""
    ones = torch.ones(3)
    z = torch.zeros(3)

    V = viscous_rhs_fd(
        density=ones,
        lap_un=z,
        lap_ut=z,
        lap_T=z,
        d_un_n=z,
        d_ut_n=z,
        d_un_t=z,
        d_ut_t=z,
        nu=0.1,
        prandtl=0.71,
        gamma=1.4,
        R_specific=1.0,
    )

    for term in (V.V_rho, V.V_un, V.V_ut, V.V_p):
        torch.testing.assert_close(term, z)


def test_viscous_normal_velocity_source_scales_linearly_with_nu() -> None:
    ones = torch.ones(2)
    z = torch.zeros(2)
    lap = torch.tensor([2.0, -1.0])

    V = viscous_rhs_fd(
        density=ones,
        lap_un=lap,
        lap_ut=z,
        lap_T=z,
        d_un_n=z,
        d_ut_n=z,
        d_un_t=z,
        d_ut_t=z,
        nu=0.05,
        prandtl=1.0,
        gamma=1.4,
        R_specific=1.0,
    )

    torch.testing.assert_close(V.V_un, 0.05 * lap)
