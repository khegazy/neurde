# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The numerical dissipation of the reconstructions on a smooth wave, through both the finite-volume
transports (`neurde/solver/finite_volume/reconstruction/`).

A limited slope reads a smooth extremum as a shock and flattens it, so a shear wave on a few
tens of cells decays by more than its viscosity says, by an amount that follows the speed of
the nodes and not the speed of the flow (the lower the Mach number, the larger the share). The
fifth-order schemes do not clip it. The ratio of the measured decay to ``nu k^2`` is 1 when
the transport adds nothing.
"""

from __future__ import annotations

import pytest
from tests.support.finite_volume_shear import shear_decay_ratio

MUSCL = "case.solver.transport.reconstruction.muscl=true"
"""The fixture steps the face pass at first order: the reconstruction is switched on."""
DUGKS = "++case.solver.transport.reconstruction.scheme="
SEMI_LAGRANGIAN = (
    "~case.solver.transport",
    "++case.solver.cfl=0.5",
    "++case.solver.transport={type: semi_lagrangian, reconstruction: %s}",
)


def sl(scheme: str) -> list[str]:
    return [SEMI_LAGRANGIAN[0], SEMI_LAGRANGIAN[1], SEMI_LAGRANGIAN[2] % scheme]


@pytest.mark.parametrize(
    "scheme", ["teno5", pytest.param("teno6", marks=pytest.mark.slow), "mp5"]
)
def test_a_fifth_order_reconstruction_adds_nothing_to_the_decay_of_a_shear_wave_on_dugks(
    scheme: str,
) -> None:
    ratio = shear_decay_ratio([MUSCL, DUGKS + scheme])

    assert ratio == pytest.approx(1.0, abs=0.03)


@pytest.mark.parametrize("scheme", ["teno5", "teno6", "mp5"])
def test_a_fifth_order_reconstruction_adds_nothing_to_the_decay_of_a_shear_wave_on_the_flux_read(
    scheme: str,
) -> None:
    ratio = shear_decay_ratio(sl(scheme))

    assert ratio == pytest.approx(1.0, abs=0.04)


@pytest.mark.parametrize(("flow", "temperature"), [(0.3, 1.0), (0.0, 0.6), (0.3, 1.4)])
def test_a_shear_wave_in_a_gas_on_the_lattice_nodes_decays_at_the_viscous_rate_whatever_its_flow_and_temperature(
    flow: float, temperature: float
) -> None:
    """
    The viscous time of a gas is ``mu / p``, the pressure of its own equilibrium, and
    the expansion of its Maxwellian on the lattice carries that stress at any velocity.

    and temperature: unlike a physics whose relaxation is taken over the variance of the
    nodes (``nu k^2 (1 - u^2 / theta)``), the gas decays at ``nu k^2``.
    """
    ratio = shear_decay_ratio(
        [MUSCL, DUGKS + "teno5"], flow=flow, temperature=temperature
    )

    assert ratio == pytest.approx(1.0, abs=0.03)


@pytest.mark.slow
def test_a_limited_slope_damps_the_wave_the_fifth_order_schemes_keep() -> None:
    limited = shear_decay_ratio([MUSCL, DUGKS + "van_leer"])
    teno = shear_decay_ratio([MUSCL, DUGKS + "teno5"])

    assert limited > 1.25
    assert limited - 1.0 > 20.0 * (teno - 1.0)
