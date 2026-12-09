# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The Sedov group's analytic reference (`simulations/sedov/reference.py`)."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("exactpack", reason="the Sedov reference needs ExactPack")
from simulations.sedov.reference import energy_from_eq60_cell, sample, shock_radius


def test_energy_from_eq60_scales_with_dx():
    e1 = energy_from_eq60_cell(4.0 / 1600)
    e2 = energy_from_eq60_cell(4.0 / 800)
    assert e2 == e1 * 2.0


def test_planar_sedov_scales():
    dx = 4.0 / 1600
    eblast = energy_from_eq60_cell(dx)
    t = 0.001
    R = shock_radius(t=t, eblast=eblast, rho0=1.0, gamma=1.4)
    assert 1.1 < R < 1.2

    x = torch.linspace(dx / 2.0, 4.0 - dx / 2.0, 401, dtype=torch.float64)
    out = sample(x, t, case_id="kallikounis_2022", gamma=1.4, dx=dx, eblast=eblast)
    assert out is not None
    assert torch.isfinite(out["density"]).all()
    assert torch.isfinite(out["velocity"]).all()
    assert torch.isfinite(out["pressure"]).all()
    assert float(out["shock_radius"]) == R
    assert 5.0 < float(out["density"].max()) < 7.0
    assert 600.0 < float(out["velocity"].abs().max()) < 700.0


def test_the_blast_holds_the_energy_it_was_given():
    """ExactPack's planar `eblast` is the energy of the half-line; the reference of a
    blast of energy E, on a symmetric domain, holds E."""
    dx = 4.0 / 1600
    eblast = energy_from_eq60_cell(dx)
    x = torch.linspace(dx / 2.0, 4.0 - dx / 2.0, 1600, dtype=torch.float64)

    out = sample(x, 0.001, case_id="kallikounis_2022", gamma=1.4, dx=dx)

    assert out is not None
    kinetic = 0.5 * out["density"] * out["velocity"] ** 2
    energy = float((kinetic + out["pressure"] / 0.4).sum()) * dx
    assert energy == pytest.approx(eblast, rel=1e-2)


def test_fig8_of_pre_106_is_the_solution_for_twice_the_energy_of_eq_60():
    """
    Its shock is at 1.46 (x = 0.53 and 3.47).

    The peak velocity is near 800 and the peak density near 5.9. That is ExactPack at
    twice the energy of [@Kallikounis2022, Eq. 60].
    """
    dx = 4.0 / 1600
    t = 0.001
    R = shock_radius(t=t, eblast=2.0 * energy_from_eq60_cell(dx), rho0=1.0, gamma=1.4)
    x = torch.linspace(dx / 2.0, 4.0 - dx / 2.0, 401, dtype=torch.float64)
    out = sample(
        x,
        t,
        case_id="kallikounis_2022",
        gamma=1.4,
        dx=dx,
        eblast=2.0 * energy_from_eq60_cell(dx),
    )

    assert out is not None
    assert 1.4 < R < 1.5
    assert 700.0 < float(out["velocity"].abs().max()) < 900.0
    assert 5.0 < float(out["density"].max()) < 7.0
