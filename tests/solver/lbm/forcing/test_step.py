# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The half-force convention of a forced model: the write of the half step into the
populations of a fresh start (neurde/solver/lbm/forcing/population_source.py), read from
the files a real simulation writes."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from tests.support.physics import lattice
from tests.support.rollout_files import (
    interrupted_rollout,
    resumed_rollout,
    written_rollout,
)

BOX = "testing/minimal_random_modes"
"""A periodic BGK box on the polynomial equilibrium: an observable-only start."""
FORCE = 1.0e-5
STEPS = 5
GRID = "case.discretization.spatial.grid=[32,32]"
VISCOSITIES = [
    pytest.param(1000.0, id="tau_0.5055"),
    pytest.param(5.5, id="tau_1.5"),
]
"""Reynolds numbers of the 32x32 box with relaxation times 0.5055 and 1.5."""


CONSTANT = f"type: constant, force: [{FORCE}, 0.0]"
LINEAR_RATE = 3.0e-4
LINEAR = f"type: linear, rate: {LINEAR_RATE}"
RANDOM_MODES = (
    "type: random_modes, seed: 3, correlation_time: 5.0, variance: 1.0e-11, "
    "maximum_mode: 2.0"
)


def _law(body: str) -> tuple[str, str]:
    """The overrides that make *body* (a law's settings) the box's forcing."""
    return (
        "~case.physics.forcing_term",
        f"+case.physics.forcing_term={{{body}}}",
    )


def _box(
    law: Sequence[str], reynolds: float, tmp_path: Path, *, steps: int = STEPS
) -> Path:
    return written_rollout(
        BOX,
        *law,
        f"case.physics.parameters.reynolds={reynolds}",
        GRID,
        tmp_path=tmp_path,
        steps=steps,
    )


def _read(path: Path, name: str) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        return np.asarray(handle[name])


def _velocity(path: Path) -> np.ndarray:
    return _read(path, "observables/velocity")


def _momentum(path: Path) -> np.ndarray:
    """The total ``sum(rho u)`` of the initial condition and of each recorded state, as
    ``(D, STEPS + 1)``."""
    density = np.concatenate(
        [
            _read(path, "initial_conditions/observables/density"),
            _read(path, "observables/density"),
        ],
        axis=2,
    )
    velocity = np.concatenate(
        [_read(path, "initial_conditions/observables/velocity"), _velocity(path)],
        axis=2,
    )
    return (density * velocity).sum(axis=(3, 4))[0]


@pytest.mark.parametrize("reynolds", VISCOSITIES)
def test_a_constant_force_adds_its_momentum_every_step_from_the_first(
    reynolds: float, tmp_path: Path
) -> None:
    """
    A uniform force ``F`` on a periodic box adds exactly ``F`` of momentum per cell per
    step to a flow with none, the first step included, at any viscosity: the
    populations.

    carry the half force from the start, so no step is short by
    ``(1/(2 tau) - 1/2) F`` ([@Guo2002a]; the recorded velocity is
    ``sum f c / rho + F / (2 rho)``). The initial condition's own record is the
    intended velocity, not the raw one.
    """
    path = _box(_law(CONSTANT), reynolds, tmp_path)

    momentum = _momentum(path)
    mass = _read(path, "initial_conditions/observables/density").sum()
    expected = FORCE * mass * np.arange(STEPS + 1)
    np.testing.assert_allclose(momentum[0], expected, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(momentum[1], momentum[1, 0], rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("reynolds", VISCOSITIES)
def test_the_initialised_populations_carry_the_intended_velocity(
    reynolds: float, tmp_path: Path
) -> None:
    """
    The populations the first step starts from give back the initial condition's
    velocity once the half force is added: ``sum f c / rho + F / (2 rho) = u0``. This is
    the statement of docs/lattice-boltzmann/forcing.qmd on the startup shift.
    """
    path = _box(_law(CONSTANT), reynolds, tmp_path, steps=1)

    populations = torch.from_numpy(_read(path, "initial_conditions/mesoscopic/dists/F"))
    density = _read(path, "initial_conditions/observables/density")
    intended = _read(path, "initial_conditions/observables/velocity")
    raw = torch.einsum("bqt...,qd->bdt...", populations, lattice("D2Q9").velocities)
    force = np.array([FORCE, 0.0]).reshape(1, 2, 1, 1, 1)
    recovered = raw.numpy() / density + 0.5 * force

    np.testing.assert_allclose(recovered, intended, rtol=0.0, atol=1e-13)


def test_a_resumed_forced_run_is_not_shifted_again(tmp_path: Path) -> None:
    """A checkpoint holds populations already in the half-force convention: a resume
    adds nothing to them and the run continues as if it had not stopped."""
    overrides = (
        *_law(CONSTANT),
        "case.physics.parameters.reynolds=1000",
        GRID,
    )
    straight = written_rollout(
        BOX, *overrides, tmp_path=tmp_path / "straight", steps=STEPS
    )
    interrupted_rollout(
        BOX, *overrides, tmp_path=tmp_path / "resumed", stop_at=2, steps=STEPS
    )
    resumed = resumed_rollout(
        BOX, *overrides, tmp_path=tmp_path / "resumed", steps=STEPS
    )

    np.testing.assert_allclose(
        _momentum(resumed), _momentum(straight), rtol=0.0, atol=1e-13
    )
    np.testing.assert_allclose(_velocity(resumed), _velocity(straight), atol=1e-13)


def test_a_linear_law_adds_its_rate_times_the_velocity_in_the_first_step(
    tmp_path: Path,
) -> None:
    """
    The force of a linear law is ``rho A (u - mean u)``, and a Taylor-Green mode has no
    mean: the first step gains ``A u0`` over the unforced run (the viscous decay and the
    ``O(A)`` half-force terms are smaller: it is 1 to 6e-5). A start on the equilibrium
    loses the ``c_s^2 k^2`` of it that streaming spreads to the neighbouring cells, which
    is 1.3 % at ``k = 2 pi / 32``. The consistent start holds that spread in its
    non-equilibrium part, so the step does not lose it. A start that loses the half-force
    shift delivers about half of it.
    """
    forced_path = _box(_law(LINEAR), 1000.0, tmp_path / "forced", steps=1)
    unforced_path = written_rollout(
        BOX,
        "~case.physics.forcing_term",
        "case.physics.parameters.reynolds=1000",
        GRID,
        tmp_path=tmp_path / "unforced",
        steps=1,
    )
    initial = _read(forced_path, "initial_conditions/observables/velocity")

    gain = _velocity(forced_path) - _velocity(unforced_path)

    delivered = (gain * initial).sum() / (LINEAR_RATE * (initial * initial).sum())
    assert delivered == pytest.approx(1.0, abs=2e-4)
