# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Per-case initial conditions of the homogeneous isotropic turbulence cases: a seeded,
divergence-free field at the case's kinetic energy.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from neurde.config.project import load_group_module
from neurde.initialization.context import InitializeContext
from neurde.initialization.loader import run_initialize
from neurde.physics_schemes.base.freestream import freestream_speed
from neurde.simulation.access import kinetic_solver_of
from tests.support.assertions import present
from tests.support.cases import compose_case
from tests.support.solvers import build_solver
from tests.support.spectral import poisson_residual


@pytest.mark.parametrize(
    ("case", "grid", "velocity_dim"),
    [
        ("homogeneous_isotropic_turbulence/Re-50k_Ma-1en1", [16, 16], 2),
        ("homogeneous_isotropic_turbulence/Re-50k_Ma-1en1_3d", [8, 8, 8], 3),
    ],
)
def test_hit_initialize(case: str, grid: list[int], velocity_dim: int) -> None:
    run_cfg = compose_case(
        case,
        [
            f"case.discretization.spatial.grid={grid}",
            "case.discretization.temporal.grid=10",
        ],
    )
    solver, discretization = build_solver(run_cfg)
    fields = run_initialize(kinetic_solver_of(solver), run_cfg, discretization).fields
    grid_shape = tuple(present(discretization.spatial.grid))

    # The seeded entropic scale, which the entropic collision declares, is the only
    # mesoscopic leaf an observable-only IC paints.
    assert set(fields.mesoscopic) == {"entropic_scale"}
    assert len(fields.dists) == 0
    assert fields.observables["density"].shape == (1, 1, *grid_shape)
    assert fields.observables["velocity"].shape == (1, velocity_dim, *grid_shape)
    assert fields.mesoscopic["entropic_scale"].shape == (1, 1, *grid_shape)

    velocity = fields.observables["velocity"][0]
    assert fields.observables["density"].min().item() > 0.0
    for component in range(velocity_dim):
        rms = torch.sqrt(torch.mean(velocity[component] ** 2)).item()
        assert rms > 0.0, f"velocity component {component} is degenerate"

    u_sq_sum = sum(velocity[d] ** 2 for d in range(velocity_dim))
    kinetic_energy = 0.5 * torch.mean(u_sq_sum).item()
    velocity_init = freestream_speed(kinetic_solver_of(solver).physics)
    if isinstance(velocity_init, torch.Tensor):
        velocity_init = velocity_init.item()
    kinetic_target = 0.5 * velocity_init**2
    assert abs(kinetic_energy - kinetic_target) / kinetic_target < 1e-8

    # Rogallo IC should be divergence-free in Fourier space.
    fft_dims = list(range(velocity_dim))
    k_1d = [
        torch.fft.fftfreq(n, d=1.0 / n, device=velocity.device, dtype=velocity.dtype)
        for n in grid_shape
    ]
    k_components = list(torch.meshgrid(*k_1d, indexing="ij"))
    dk = [2.0 * math.pi / n for n in grid_shape]
    div_hat = sum(
        1j * dk[d] * k_components[d] * torch.fft.fftn(velocity[d], dim=fft_dims)
        for d in range(velocity_dim)
    )
    assert torch.max(torch.abs(div_hat)).item() < 1e-8


class _DispatchReachedError(Exception):
    def __init__(self, kwargs: dict[str, float]) -> None:
        super().__init__("the distributed initializer was called")
        self.kwargs = kwargs


def test_a_bgk_case_paints_no_mesoscopic_leaf() -> None:
    """BGK declares no entropic scale, so the initializer paints none."""
    run_cfg = compose_case(
        "homogeneous_isotropic_turbulence/Re-1k_Ma-1en1_linear_forced_3d",
        [
            "case.discretization.spatial.grid=[8,8,8]",
            "case.discretization.temporal.grid=10",
        ],
    )
    solver, discretization = build_solver(run_cfg)
    fields = run_initialize(kinetic_solver_of(solver), run_cfg, discretization).fields

    assert set(fields.mesoscopic) == set()
    assert fields.observables["velocity"].shape == (1, 3, 8, 8, 8)


@pytest.mark.parametrize(
    ("overrides", "density", "velocity", "cs_squared"),
    [
        ([], 1.0, None, None),
        (
            [
                "case.initial_conditions.density=1.25",
                "case.initial_conditions.velocity=0.03",
            ],
            1.25,
            0.03,
            (0.03 / 0.1) ** 2,
        ),
    ],
)
def test_the_distributed_initializer_gets_the_density_and_amplitude_the_serial_path_uses(
    monkeypatch: pytest.MonkeyPatch,
    overrides: list[str],
    density: float,
    velocity: float | None,
    cs_squared: float | None,
) -> None:
    """
    The ``initial_conditions`` density and velocity reach the multi-rank painter.

    The distributed module needs ``mpi4py``, so a stand-in records what the dispatch
    hands it. A case that states an amplitude takes ``cs^2 = (U / Ma)^2`` like the
    serial path, and one that states none takes the lattice values of the physics.
    """
    run_cfg = compose_case(
        "homogeneous_isotropic_turbulence/Re-50k_Ma-1en1",
        ["case.discretization.spatial.grid=[16, 16]", *overrides],
    )
    solver, discretization = build_solver(run_cfg)
    solver = kinetic_solver_of(solver)
    group = load_group_module("homogeneous_isotropic_turbulence", "initialize")

    class StandIn:
        @staticmethod
        def init_hit_distributed(*_: object, **kwargs: float) -> None:
            raise _DispatchReachedError(kwargs)

    monkeypatch.setattr(group, "_hit_uses_distributed_ic", lambda _: True)
    monkeypatch.setattr(group, "_load_initialize_distributed", lambda: StandIn)
    ctx = InitializeContext.from_run(run_cfg, discretization)
    with pytest.raises(_DispatchReachedError) as raised:
        group.init_hit(solver, ctx)
    got = raised.value.kwargs

    expected_velocity = (
        velocity if velocity is not None else freestream_speed(solver.physics)
    )
    if isinstance(expected_velocity, torch.Tensor):
        expected_velocity = expected_velocity.item()
    expected_cs_squared = (
        cs_squared if cs_squared is not None else solver.lattice.reference_temperature
    )
    assert got["reference_density"] == pytest.approx(density)
    assert got["rms_velocity"] == pytest.approx(expected_velocity)
    assert got["cs_squared"] == pytest.approx(expected_cs_squared)


def test_the_serial_initializer_hands_the_numbers_of_the_painted_field_to_the_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The check receives what a reader of the painted observables computes from them."""
    run_cfg = compose_case(
        "homogeneous_isotropic_turbulence/Re-50k_Ma-1en1_3d",
        ["case.discretization.spatial.grid=[8, 8, 8]"],
    )
    solver, discretization = build_solver(run_cfg)
    solver = kinetic_solver_of(solver)
    group = load_group_module("homogeneous_isotropic_turbulence", "initialize")
    received: dict[str, Any] = {}
    monkeypatch.setattr(
        group, "check_synthesized_state", lambda **numbers: received.update(numbers)
    )

    ctx = InitializeContext.from_run(run_cfg, discretization)
    fields = group.init_hit(solver, ctx).fields
    velocity = fields.observables["velocity"][0]
    density = fields.observables["density"]
    rms = [torch.sqrt(torch.mean(velocity[d] ** 2)).item() for d in range(3)]
    assert received["component_rms"] == pytest.approx(rms)
    assert received["mean_velocity"] == pytest.approx(
        [velocity[d].mean().item() for d in range(3)]
    )
    assert received["kinetic_energy"] == pytest.approx(
        0.5 * torch.mean(velocity.square().sum(dim=0)).item()
    )
    assert received["kinetic_target"] == pytest.approx(
        0.5 * freestream_speed(solver.physics) ** 2
    )
    assert received["target_rms"] == pytest.approx(
        freestream_speed(solver.physics) / math.sqrt(3)
    )
    assert received["min_density"] == pytest.approx(density.min().item())
    assert 0.0 <= received["max_divergence"] < 1e-8


GOOD_STATE = {
    "max_divergence": 1e-12,
    "kinetic_energy": 1.5e-3,
    "kinetic_target": 1.5e-3,
    "mean_velocity": [1e-13, -1e-13, 0.0],
    "component_rms": [0.0577, 0.0600, 0.0550],
    "target_rms": 0.0577,
    "min_density": 0.99,
}


def test_a_sound_synthesized_state_passes_its_check() -> None:
    checks = load_group_module("homogeneous_isotropic_turbulence", "checks")

    assert checks.check_synthesized_state(**GOOD_STATE) is None


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"max_divergence": 1e-7}, "divergence-free"),
        ({"kinetic_energy": 1.5e-3 * (1.0 + 1e-9)}, "Kinetic energy"),
        ({"mean_velocity": [0.0, 0.0, 1e-9]}, "mean velocity in component 2"),
        (
            {"component_rms": [0.0577, 0.0577 * 1.2, 0.0577]},
            "anisotropy in component 1",
        ),
        ({"min_density": 0.0}, "Negative density"),
        ({"min_density": -0.1}, "Negative density"),
    ],
    ids=[
        "divergence",
        "energy",
        "mean",
        "isotropy",
        "zero_density",
        "negative_density",
    ],
)
def test_a_synthesized_state_that_misses_a_limit_is_refused(
    change: dict[str, object], message: str
) -> None:
    checks = load_group_module("homogeneous_isotropic_turbulence", "checks")

    with pytest.raises(ValueError, match=message):
        checks.check_synthesized_state(**{**GOOD_STATE, **change})


@pytest.mark.parametrize(
    ("case", "grid"),
    [
        ("homogeneous_isotropic_turbulence/Re-50k_Ma-1en1", [16, 16]),
        ("homogeneous_isotropic_turbulence/Re-50k_Ma-1en1_3d", [8, 8, 8]),
    ],
)
def test_the_painted_density_solves_the_pressure_poisson_equation(
    case: str, grid: list[int]
) -> None:
    """``p = cs^2 (rho - rho0)`` obeys ``laplacian(p) = -rho0 d_a d_b (u_a u_b)``."""
    run_cfg = compose_case(case, [f"case.discretization.spatial.grid={grid}"])
    solver, discretization = build_solver(run_cfg)
    trial = kinetic_solver_of(solver)
    fields = run_initialize(trial, run_cfg, discretization).fields
    velocity = fields.observables["velocity"][0].numpy()
    density = fields.observables["density"][0, 0].numpy()
    rho0 = float(density.mean())
    pressure = trial.lattice.reference_temperature * (density - rho0)

    residual, scale = poisson_residual(velocity, pressure, rho0)

    assert scale > 0.0
    assert residual <= 1e-12 * scale
