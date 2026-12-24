# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A ``drive:`` block drives the same thing in a case written in Python as in a composed
one.

The library tutorial promises that a case stated in Python is the same case. A ``drive:``
becomes a track and a binding in the run model, so no loader step stands between the
two paths. See ``docs/utils/runtime-control.qmd``.
"""

from __future__ import annotations

import neurde
import pytest
import torch
from neurde.api.boundaries import BoundaryConditions, PeriodicAxes
from neurde.api.closures import PolynomialClosure
from neurde.api.collisions import BGKCollision
from neurde.api.config import (
    DiscretizationConfig,
    LatticeConfig,
    SimulationConfig,
    SolverRunConfig,
    SpatialDiscretizationConfig,
    TemporalDiscretizationConfig,
)
from neurde.api.forcing import MultipoleSourceConfig, MultipoleSourcesForcingTermConfig
from neurde.api.initialization import initial_state
from neurde.api.physics import (
    AcousticParameters,
    AcousticPhysicsConfig,
    AcousticReferenceSpec,
)
from neurde.api.runtime import (
    BindingConfig,
    NeurdeProcessLog,
    RuntimeControlConfig,
    TrackConfig,
    TrackReference,
    single_process_config,
)
from neurde.api.solvers import LBMSolverConfig
from tests.support.assertions import present
from tests.support.cases import compose_case

GAIN = TrackConfig(type="ricker", frequency=0.03)
STEPS = 20


def _at_rest(x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
    x, y = torch.meshgrid(x, y, indexing="ij")
    return {
        "density": torch.ones_like(x),
        "velocity": torch.zeros(*x.shape, 2, dtype=x.dtype),
        "temperature": torch.full_like(x, 1 / 3),
    }


def _case(drive: dict[str, TrackConfig | TrackReference] | None) -> SimulationConfig:
    source = MultipoleSourceConfig(
        type="monopole",
        control_id="source",
        position=[8.5, 8.5],
        amplitude=1e-3,
        width=2.0,
        drive=drive,
    )
    return SimulationConfig(
        id="python_drive",
        group=None,
        units="lattice",
        discretization=DiscretizationConfig(
            spatial=SpatialDiscretizationConfig(grid=[16, 16], resolution=1),
            temporal=TemporalDiscretizationConfig(grid=STEPS, resolution=1),
        ),
        physics=AcousticPhysicsConfig(
            parameters=AcousticParameters(
                kinematic_viscosity=0.1, reference=AcousticReferenceSpec(density=1.0)
            ),
            forcing_term=MultipoleSourcesForcingTermConfig(sources=[source]),
        ),
        lattice=LatticeConfig(type="D2Q9"),
        solver=LBMSolverConfig(),
        collision=BGKCollision(),
        equilibrium_closure={"F": PolynomialClosure()},
        boundary_conditions=BoundaryConditions(Periodic=PeriodicAxes(axes=("x", "y"))),
    )


def _density_gain(
    drive: dict[str, TrackConfig | TrackReference] | None,
    control: RuntimeControlConfig | None,
) -> float:
    """The mean density that the source adds in ``STEPS`` steps."""
    run_cfg = SolverRunConfig(simulation=_case(drive), runtime_control=control)
    solver = neurde.build_solver(
        run_cfg,
        logger=NeurdeProcessLog.null("python_drive"),
        process_config=single_process_config(device="cpu"),
    )
    state = initial_state(solver, run_cfg, _at_rest)
    state = solver(state, pred_length=STEPS, save_results=False)
    return float(state.observables["density"][0, 0, -1].mean() - 1.0)


def test_a_source_drive_written_in_python_is_the_track_and_binding_of_a_composed_case() -> (
    None
):
    composed = compose_case("testing/control_source_drive")

    python = SolverRunConfig(simulation=composed.simulation)

    assert python.runtime_control == present(composed.runtime_control)


def test_an_obstacle_drive_written_in_python_is_the_track_and_binding_of_a_composed_case() -> (
    None
):
    composed = compose_case("motion/cylinder_radius_ramp")

    python = SolverRunConfig(simulation=composed.simulation)

    assert python.runtime_control == present(composed.runtime_control)


def test_a_run_that_holds_its_folded_drivers_folds_to_itself() -> None:
    composed = compose_case("testing/control_source_drive")

    again = SolverRunConfig(
        simulation=composed.simulation, runtime_control=composed.runtime_control
    )

    assert again.runtime_control == present(composed.runtime_control)


def test_a_source_drive_in_python_drives_the_source() -> None:
    track = RuntimeControlConfig(
        tracks={"source.gain": GAIN},
        bindings=[
            BindingConfig(
                track="source.gain", target="forcing.params.sources.source.gain"
            )
        ],
    )

    undriven = _density_gain(None, None)
    driven = _density_gain({"gain": GAIN}, None)

    assert driven != pytest.approx(undriven, abs=1e-6)
    assert driven == pytest.approx(_density_gain(None, track), abs=1e-12)
