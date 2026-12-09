# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/lbm/solver.py`: a closed (periodic) LBM rollout conserves what the
collision conserves.

Mass and momentum are exact invariants of a BGK collision: the equilibrium is
constructed to reproduce them, so relaxation toward it cannot change them, and streaming
on an integer lattice is a permutation. In a periodic domain with no sources there is
nowhere for them to go either, so their spatial sums are constant to rounding, step after
step: a whole-system identity no single-component test covers.

This catches a family the decay-rate tests structurally cannot. A shear-wave or
resistivity measurement fits an exponential to an amplitude, so it averages over the
field and is blind to a defect that redistributes or slowly leaks a conserved quantity:
a wrong-signed source term, an equilibrium whose moments do not match the state it was
built from, or a boundary link table that drops a population.

Deliberate exclusions, each for a physical reason:

- **Open-boundary cases.** ``sod/subsonic`` composes ``boundary_conditions: open_ends``, so mass genuinely
  leaves the domain (1.5e-2 relative over 8 steps); the compressible leg rebuilds that
  case with periodic boundaries.
- **Acoustic with sources.** The monopole/dipole terms inject mass and momentum by
  construction.
- **Shallow water.** ``shallow_water/test_run`` is not stable at a reduced test
  resolution (the gravity-wave speed exceeds the lattice sound speed at 16x16), so a
  ledger there would measure the blow-up.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.initialization.context import InitializeContext
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.rollout_results import forecast_on
from tests.support.cases import (
    CASE_MHD_ORSZAG,
    CASE_SOD_SUBSONIC,
    CASE_TGV_RE50K,
    apply_periodic_box,
    compose_case,
    load_case_initialize,
)
from tests.support.solvers import (
    build_solver,
    fresh_solver_for,
    rollout_from_observables,
)

pytestmark = pytest.mark.usefixtures("float64_default")

STEPS = 8


def _spatial_sum(field: torch.Tensor, n_spatial: int) -> torch.Tensor:
    """Sum over the trailing spatial axes only, keeping batch/channel/time."""
    return field.sum(dim=tuple(range(field.ndim - n_spatial, field.ndim)))


def _relative_drift(series: torch.Tensor, scale: float | None = None) -> float:
    """
    Peak-to-peak spread of a per-step series over a reference magnitude.

    Mass has a large nonzero value, so its own mean is the natural reference. NET
    momentum is ~0 for any symmetric initial condition (a shear wave or a Taylor-Green
    vortex carries none), so dividing by it would blow a machine-precision drift up into
    a meaningless ratio: the caller passes the TOTAL ABSOLUTE momentum instead.
    """
    flat = series.flatten()
    if scale is None:
        scale = float(flat.abs().mean())
        assert scale > 0.0, "conserved quantity is identically zero: pass a scale"
    return float((flat.max() - flat.min()).abs()) / scale


def _channel_drifts(
    field: torch.Tensor, n_spatial: int, scale: float | None = None
) -> list[float]:
    """Each channel's relative drift, separately: summing a (near-)cancelling pair of
    components together would hide a drift in one of them."""
    totals = _spatial_sum(field, n_spatial)
    channels = totals.reshape(totals.shape[0], totals.shape[1], -1)
    return [
        _relative_drift(channels[:, channel], scale)
        for channel in range(channels.shape[1])
    ]


def _momentum_scale(density: torch.Tensor, velocity: torch.Tensor) -> float:
    """Total ABSOLUTE momentum: the reference for a net-zero momentum drift."""
    return float(_spatial_sum((density * velocity).abs(), 2).abs().max())


_DRIFT_MESSAGE = (
    "Mass and momentum are exact collision invariants in a closed periodic domain, so a "
    "drift above rounding means the equilibrium's moments disagree with the state, a "
    "source term has the wrong sign, or streaming/boundary indexing loses populations"
)


# ----------------------- weakly compressible (TGV, periodic) ------------------ #


def test_taylor_green_conserves_mass_and_momentum() -> None:
    """The natively periodic workhorse: both invariants at machine precision (measured:
    mass 1.1e-15, momentum 4.8e-15 relative over 8 steps)."""
    run_cfg = compose_case(CASE_TGV_RE50K)
    apply_periodic_box(run_cfg, (16, 16), steps=STEPS)
    solver, discretization = build_solver(run_cfg)
    initial = load_case_initialize(run_cfg)(
        kinetic_solver_of(solver), InitializeContext.from_run(run_cfg, discretization)
    )
    with torch.no_grad():
        fields = kinetic_solver_of(solver).seed_populations_from_observables(
            initial.fields, population_corrector=initial.population_corrector
        )
        _, results = forecast_on(
            solver(
                fields,
                population_corrector=initial.population_corrector,
                pred_length=STEPS,
                save_results=False,
                resume_simulation=True,
            )
        )

    density, velocity = results["density"], results["velocity"]
    mass = _channel_drifts(density, 2)
    momentum = _channel_drifts(
        density * velocity, 2, scale=_momentum_scale(density, velocity)
    )
    assert max(mass) < 1e-12, f"TGV mass drifted {mass}: {_DRIFT_MESSAGE}"
    assert max(momentum) < 1e-12, f"TGV momentum drifted {momentum}: {_DRIFT_MESSAGE}"


# --------------------------- compressible (periodic) ------------------------- #


@pytest.fixture(scope="module")
def compressible_results() -> dict[str, torch.Tensor]:
    """A periodic compressible rollout from a small transverse shear wave, through the
    sod case's entropic-BGK + stabilizer stack (the compressible collide needs a
    stabilized time scale)."""
    n_x, n_y = 16, 8
    run_cfg = compose_case(CASE_SOD_SUBSONIC)
    apply_periodic_box(run_cfg, (n_x, n_y), steps=STEPS)
    solver, _ = build_solver(run_cfg)
    velocity = torch.zeros(1, 2, n_x, n_y, dtype=torch.float64)
    x = torch.arange(n_x, dtype=torch.float64)
    velocity[0, 1] = (
        (0.01 * torch.sin(2.0 * math.pi * x / n_x)).unsqueeze(-1).expand(n_x, n_y)
    )
    observables = {
        "density": torch.ones(1, 1, n_x, n_y, dtype=torch.float64),
        "velocity": velocity,
        "temperature": 0.35 * torch.ones(1, 1, n_x, n_y, dtype=torch.float64),
    }
    return rollout_from_observables(
        solver, observables, steps=STEPS, resume_simulation=True
    )


def test_compressible_conserves_mass_and_momentum(
    compressible_results: dict[str, torch.Tensor],
) -> None:
    """Both exact invariants hold at machine precision through the full entropic-BGK +
    stabilizer stack: the stabilizer changes the relaxation RATE, which cannot touch a
    collision invariant (measured: mass 1.1e-16, momentum 1.3e-15 over 8 steps)."""
    density, velocity = (
        compressible_results["density"],
        compressible_results["velocity"],
    )

    mass = _channel_drifts(density, 2)
    momentum = _channel_drifts(
        density * velocity, 2, scale=_momentum_scale(density, velocity)
    )

    assert max(mass) < 1e-12, f"compressible mass drifted {mass}: {_DRIFT_MESSAGE}"
    assert max(momentum) < 1e-12, (
        f"compressible momentum drifted {momentum}: {_DRIFT_MESSAGE}"
    )


def test_compressible_conserves_total_energy(
    compressible_results: dict[str, torch.Tensor],
) -> None:
    """
    Total energy is an exact invariant too, through the full stack (G relaxes toward a
    Levermore equilibrium whose zeroth moment is the energy; the stabilizer only changes
    the rate).

    It once drifted by 9.4e-7 over these 8 steps: the equilibrium's Newton solve
    stops at a residual of ``atol = 1e-6`` and the relaxation turned what that left in the
    zeroth moment into energy at every step (``maxent_newton_solve`` now solves that
    moment exactly).
    """
    total_energy = _spatial_sum(
        compressible_results["density"] * compressible_results["specific_energy"], 2
    ).flatten()

    drift = _relative_drift(total_energy)

    assert drift < 1e-12, f"total energy drifted {drift:.3e} over {STEPS} steps"


def test_compressible_conserves_total_energy_where_the_temperature_varies() -> None:
    """A periodic box at rest with ``T = 0.2 + 0.02 sin y``: ``sum G = 2 rho E`` grew by
    7.6e-5 per step on 384 (a uniform temperature kept it, the Newton residual of the
    equilibrium being then zero)."""
    n_x, n_y, steps = 24, 16, 40
    solver = fresh_solver_for(
        "testing/minimal_compressible",
        f"case.discretization.spatial.grid=[{n_x},{n_y}]",
    )
    phase = torch.linspace(0.0, 2.0 * math.pi, n_y + 1, dtype=torch.float64)[:-1]
    temperature = (0.2 + 0.02 * torch.sin(phase)).reshape(1, 1, 1, n_y)
    observables = {
        "density": torch.ones(1, 1, n_x, n_y, dtype=torch.float64),
        "velocity": torch.zeros(1, 2, n_x, n_y, dtype=torch.float64),
        "temperature": temperature.expand(1, 1, n_x, n_y).clone(),
    }

    results = rollout_from_observables(
        solver, observables, steps=steps, equilibrium_start=True
    )

    total_energy = _spatial_sum(results["density"] * results["specific_energy"], 2)
    assert _relative_drift(total_energy.flatten()) < 1e-12


# ---------------------------------- MHD -------------------------------------- #


def test_mhd_conserves_mass() -> None:
    """Mass is conserved at machine precision through the vector-Gmag path (measured
    7.8e-16 over 8 steps): the magnetic population streams per alpha-component through a
    separate operator, so this also guards that it does not leak the fluid population."""
    n = 16
    run_cfg = compose_case(CASE_MHD_ORSZAG)
    apply_periodic_box(run_cfg, (n, n), steps=STEPS)
    solver, _ = build_solver(run_cfg)
    magnetic = torch.zeros(1, 2, n, n, dtype=torch.float64)
    x = torch.arange(n, dtype=torch.float64)
    magnetic[0, 1] = (
        (1e-3 * torch.sin(2.0 * math.pi * x / n)).unsqueeze(-1).expand(n, n)
    )
    observables = {
        "density": torch.ones(1, 1, n, n, dtype=torch.float64),
        "velocity": torch.zeros(1, 2, n, n, dtype=torch.float64),
        "magnetic_field": magnetic,
    }
    results = rollout_from_observables(
        solver, observables, steps=STEPS, resume_simulation=True
    )

    mass = _channel_drifts(results["density"], 2)
    assert max(mass) < 1e-12, f"MHD mass drifted {mass}: {_DRIFT_MESSAGE}"
