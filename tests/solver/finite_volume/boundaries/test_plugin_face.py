# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A boundary face that a project adds for the finite-volume solver.

The face registers its config model with `FACE_CONFIGS` and its behaviour with
`register_finite_volume_face`, as a plugin does. A case then names it by ``type`` on a domain
face, alone or nested in a split face, and the step uses the ghost state that the
behaviour gives. The face here states a state under its own tag and keys, so a run with
it must equal the run with the built-in ``fixed_state``, bit for bit, on each transport.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import pytest
import torch
from neurde.config.common.boundary_conditions import (
    FACE_CONFIGS,
    BoundaryConditions,
    BoundaryFace,
    FiniteVolumeBoundaryConditionError,
    FixedStateFace,
    NestableFace,
    NeumanFace,
    OutflowFace,
    SplitFace,
)
from neurde.config.plugins import ensure_package_plugins
from neurde.initialization.context import InitializeContext
from neurde.initialization.loader import stage_boundary
from neurde.io.rollout.geometry_metadata import BoundaryDisplayStyle
from neurde.simulation.rollout_results import forecast_on
from neurde.solver.finite_volume.boundaries.behaviour import FiniteVolumeFaceBehaviour
from neurde.solver.finite_volume.boundaries.display import face_overlays
from neurde.solver.finite_volume.boundaries.ghost_states import (
    GhostContext,
    SolverScales,
    fixed_state,
    in_solver_units,
)
from neurde.solver.finite_volume.boundaries.registry import (
    FINITE_VOLUME_FACE_REGISTRY,
    finite_volume_face,
    register_finite_volume_face,
)
from neurde.solver.finite_volume.boundaries.resolution import (
    resolve_finite_volume_axis_map,
)
from tests.support.assertions import narrow, present
from tests.support.cases import compose_case
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import build_finite_volume, solver_default_dtype

if TYPE_CHECKING:
    from neurde.solver.finite_volume.transport.ghosts import DomainEdges, Layers

TAG = "stated_for_test"
UNREGISTERED_TAG = "unregistered_for_test"
CASE = "testing/finite_volume_2d_uniform"
CELLS = 16
STEPS = 4
TRANSPORTS = {
    "face_flux": [],
    "semi_lagrangian": [
        "~case.solver.transport",
        "++case.solver.transport={type: semi_lagrangian, reconstruction: mp5}",
        "case.solver.cfl=0.5",
    ],
}
STATE = (1.1, 0.05, 0.02, 1.2)
STYLE = BoundaryDisplayStyle(key=TAG, label="stated", color="#123456")
Tensor = torch.Tensor


class StatedForTestFace(BoundaryFace, NestableFace):
    """The face of a project: a stated state, under its own keys."""

    families = frozenset({"finite_volume"})
    type: Literal["stated_for_test"] = "stated_for_test"
    density: float
    velocity: tuple[float, ...]
    pressure: float

    def states_pressure(self) -> bool:
        """Tell whether the face states a state by its pressure: it does."""
        return True


class UnregisteredForTestFace(BoundaryFace):
    """A face of a project that is for the finite-volume solver and has no finite-volume behaviour."""

    families = frozenset({"finite_volume"})
    type: Literal["unregistered_for_test"] = "unregistered_for_test"


class StatedBehaviour(FiniteVolumeFaceBehaviour[StatedForTestFace]):
    """The finite-volume behaviour of the face: it evaluates as the built-in fixed state does."""

    calls: ClassVar[list[str]] = []
    display = STYLE

    def in_solver_units(
        self, spec: StatedForTestFace, scales: SolverScales
    ) -> StatedForTestFace:
        """Convert the three keys."""
        self.calls.append("in_solver_units")
        return spec.model_copy(
            update={
                "density": spec.density * scales.mass,
                "velocity": tuple(u * scales.velocity for u in spec.velocity),
                "pressure": spec.pressure * scales.pressure,
            }
        )

    def states(self, spec: StatedForTestFace) -> Mapping[str, tuple[float, ...]]:
        """Name the state, so that the resolution checks its length."""
        return {"state": (spec.density, *spec.velocity, spec.pressure)}

    def ghost_primitives(
        self,
        spec: StatedForTestFace,
        observables: Mapping[str, Tensor],
        ctx: GhostContext,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Give the ghost observables of the state."""
        self.calls.append("ghost_primitives")
        return fixed_state(
            observables,
            (spec.density, *spec.velocity, spec.pressure),
            kinetics=ctx.kinetics,
        )

    def ghost_moments(
        self,
        spec: StatedForTestFace,
        edges: DomainEdges,
        near: Layers,
        ctx: GhostContext,
    ) -> Layers:
        """Give the moments of the Maxwellian of the state."""
        self.calls.append("ghost_moments")
        return edges.maxwellian((spec.density, *spec.velocity, spec.pressure), near)


@pytest.fixture
def project_face() -> Generator[None]:
    """Register the project's face for one test and take it away after."""
    FACE_CONFIGS.register(StatedForTestFace)
    FACE_CONFIGS.register(UnregisteredForTestFace)
    register_finite_volume_face(TAG)(StatedBehaviour)
    StatedBehaviour.calls.clear()
    yield
    del FACE_CONFIGS.models[TAG]
    del FACE_CONFIGS.models[UNREGISTERED_TAG]
    del FINITE_VOLUME_FACE_REGISTRY[TAG]


def _stated(state: tuple[float, ...] = STATE) -> str:
    density, *velocity, pressure = state
    return (
        f"{{type: {TAG}, density: {density}, velocity: {list(velocity)}, "
        f"pressure: {pressure}}}"
    )


def _fixed(state: tuple[float, ...] = STATE) -> str:
    return f"{{type: fixed_state, state: {list(state)}}}"


def _split(below: str) -> str:
    return (
        f"{{type: split, threshold: 8.0, below_or_equal: {below}, above: reflective}}"
    )


def _faces(low: str, transport: str) -> list[str]:
    return [
        f"case.discretization.spatial.grid=[{CELLS},{CELLS}]",
        f"case.discretization.spatial.length=[{CELLS}.0,{CELLS}.0]",
        *TRANSPORTS[transport],
        "++case.boundary_conditions.Periodic.axes=[y]",
        f"++case.boundary_conditions.x={{low: {low}, high: {{type: outflow}}}}",
    ]


def _rollout(overrides: list[str]) -> dict[str, Tensor]:
    """The recorded observables after a few steps of the gas at rest."""
    run_cfg = compose_case(
        CASE, [*overrides, f"++case.discretization.temporal.grid={STEPS}"]
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    shape = (1, 1, CELLS, CELLS)
    with solver_default_dtype(solver), torch.no_grad():
        fields = solver.initialize_from_primitives(
            {
                "density": torch.ones(shape, dtype=torch.float64),
                "velocity": torch.zeros(1, 2, CELLS, CELLS, dtype=torch.float64),
                "temperature": torch.ones(shape, dtype=torch.float64),
            }
        )
        stage_boundary(fields, InitializeContext.from_run(run_cfg), solver=solver)
        fields = solver.seed_populations_from_observables(fields)
        return forecast_on(solver(fields, pred_length=STEPS, save_results=False))[1]


def _same(plugin: dict[str, Tensor], built_in: dict[str, Tensor]) -> None:
    assert plugin.keys() == built_in.keys()
    for name in plugin:
        assert torch.equal(plugin[name], built_in[name]), name


@pytest.mark.usefixtures("project_face")
@pytest.mark.parametrize("transport", TRANSPORTS)
def test_a_face_that_a_project_registers_is_the_ghost_state_that_the_step_uses(
    transport: str,
) -> None:
    built_in = _rollout(_faces(_fixed(), transport))

    plugin = _rollout(_faces(_stated(), transport))

    _same(plugin, built_in)
    used = "ghost_primitives" if transport == "face_flux" else "ghost_moments"
    assert used in StatedBehaviour.calls
    open_face = _rollout(_faces("{type: outflow}", transport))
    assert not torch.equal(plugin["density"], open_face["density"])


@pytest.mark.usefixtures("project_face")
@pytest.mark.parametrize("transport", TRANSPORTS)
def test_a_face_that_a_project_registers_works_nested_in_a_split_face(
    transport: str,
) -> None:
    built_in = _rollout(_faces(_split(_fixed()), transport))

    plugin = _rollout(_faces(_split(_stated()), transport))

    _same(plugin, built_in)
    assert {"in_solver_units"} <= set(StatedBehaviour.calls)


@pytest.mark.usefixtures("project_face")
def test_a_face_that_a_project_registers_converts_its_numbers_with_its_own_method() -> (
    None
):
    scales = SolverScales(mass=0.5, velocity=4.0, pressure=8.0, length=0.25, time=2.0)
    conditions = BoundaryConditions.model_validate(
        {
            "x": {
                "low": {
                    "type": "split",
                    "threshold": 4.0,
                    "below_or_equal": {
                        "type": TAG,
                        "density": 2.0,
                        "velocity": [3.0, 5.0],
                        "pressure": 7.0,
                    },
                    "above": "outflow",
                },
                "high": {"type": "neuman"},
            }
        }
    )

    low = narrow(present(present(conditions.x).low), SplitFace)
    converted = in_solver_units(low, scales)
    moved = narrow(converted.below_or_equal, StatedForTestFace)

    assert (moved.density, moved.velocity, moved.pressure) == (1.0, (12.0, 20.0), 56.0)
    assert converted.above == OutflowFace(type="outflow")
    assert StatedBehaviour.calls == ["in_solver_units"]


@pytest.mark.usefixtures("project_face")
def test_the_resolution_checks_the_states_that_the_behaviour_names() -> None:
    conditions = BoundaryConditions.model_validate(
        {
            "x": {
                "low": {
                    "type": TAG,
                    "density": 1.0,
                    "velocity": [0.0],
                    "pressure": 1.0,
                },
                "high": {"type": "neuman"},
            }
        }
    )

    with pytest.raises(ValueError, match=rf"{TAG!r}: state is \(mass, \*velocity"):
        resolve_finite_volume_axis_map(conditions, spatial_dim=2)


@pytest.mark.usefixtures("project_face")
def test_the_strip_of_a_face_that_a_project_registers_has_its_style() -> None:
    face = StatedForTestFace(type=TAG, density=1.0, velocity=(0.0, 0.0), pressure=1.0)

    layers = face_overlays({"x": (face, face)}, (4, 5))

    assert [layer.style for layer in layers] == [STYLE, STYLE]


def test_a_face_that_resolves_to_another_has_no_strip_style() -> None:
    with pytest.raises(ValueError, match="no style"):
        face_overlays({"x": (NeumanFace(), NeumanFace())}, (4, 5))


@pytest.mark.usefixtures("project_face")
def test_a_face_for_finite_volume_with_no_behaviour_is_refused_with_the_registered_tags() -> (
    None
):
    conditions = BoundaryConditions.model_validate(
        {"x": {"low": {"type": UNREGISTERED_TAG}, "high": {"type": "neuman"}}}
    )

    with pytest.raises(
        FiniteVolumeBoundaryConditionError,
        match=rf"{UNREGISTERED_TAG!r}.*registered ones are",
    ):
        resolve_finite_volume_axis_map(conditions, spatial_dim=2)


def test_a_behaviour_registers_once_and_must_be_a_behaviour() -> None:
    ensure_package_plugins("neurde.solver.finite_volume.boundaries")
    outflow = FINITE_VOLUME_FACE_REGISTRY["outflow"]

    assert register_finite_volume_face("outflow")(outflow) is outflow
    with pytest.raises(ValueError, match="Duplicate finite-volume face registration"):
        register_finite_volume_face("outflow")(StatedBehaviour)
    not_a_behaviour: Any = FixedStateFace
    with pytest.raises(TypeError, match="not a FiniteVolumeFaceBehaviour"):
        register_finite_volume_face("fixed_state")(not_a_behaviour)


def test_every_face_that_a_case_can_name_for_finite_volume_has_a_behaviour() -> None:
    ensure_package_plugins("neurde.solver.finite_volume.boundaries")

    named = {
        tag
        for tag, model in FACE_CONFIGS.models.items()
        if "finite_volume" in model.families
    }

    assert named <= set(FINITE_VOLUME_FACE_REGISTRY)
    assert set(FINITE_VOLUME_FACE_REGISTRY) - named == {"periodic", "fixed_velocity"}


def test_a_tag_with_no_behaviour_is_refused_with_the_registered_tags() -> None:
    with pytest.raises(
        FiniteVolumeBoundaryConditionError, match=r"registered ones are \['"
    ):
        finite_volume_face("no_such_face")
