# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The guide page of the boundaries module runs: its cells and its plugin blocks.

`docs/api/boundaries.qmd` shows how a plugin adds a boundary face. The blocks
that the page marks with ``# plugin: <tag>`` are static text, because a cell would
leave the plugin in the global registries. This file extracts each block from the page
text and runs it, so that the page and its proof cannot drift. A fixture removes what a
block registered. The tests run each face against a tiny solver and check what the page
says about it.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Generator, Mapping
from typing import Any, Literal

import neurde
import pytest
import torch
from neurde.api.boundaries import (
    FACE_CONFIGS,
    FINITE_VOLUME_FACE_REGISTRY,
    LBM_BOUNDARY_REGISTRY,
    NESTED_FACE_CONFIGS,
    AxisFaces,
    BaseBoundary,
    BoundaryConditions,
    BoundaryFace,
    DomainFaceRef,
    FiniteVolumeFaceBehaviour,
    FixedStateFace,
    OutflowFace,
    ReflectiveFace,
    SolverScales,
    SplitFace,
    register_finite_volume_face,
    register_lbm_boundary,
)
from neurde.api.config import (
    DiscretizationConfig,
    LatticeConfig,
    SimulationConfig,
    SolverRunConfig,
    SpatialDiscretizationConfig,
    TemporalDiscretizationConfig,
)
from neurde.api.initialization import initial_state
from neurde.api.physics import (
    CompressibleFluidsParameters,
    CompressibleFluidsPhysicsConfig,
)
from neurde.api.runtime import NeurdeProcessLog, single_process_config
from neurde.api.solvers import FiniteVolumeSolverConfig, SemiLagrangianTransportConfig
from neurde.config.common.boundary_conditions import FiniteVolumeBoundaryConditionError
from neurde.config.common.discretization import resolve_discretization
from neurde.config.plugins import ensure_package_plugins
from neurde.public import PUBLIC_API
from neurde.solver.finite_volume.boundaries.display import face_overlays
from neurde.solver.finite_volume.boundaries.ghost_states import in_solver_units
from neurde.solver.finite_volume.boundaries.resolution import (
    resolve_finite_volume_axis_map,
)
from neurde.solver.lbm.boundaries.face_compose import build_domain_boundaries
from pydantic import ValidationError
from tests.contracts.suite_scan import REPO_ROOT
from tests.contracts.test_tutorial_cells import CELL, run_cells
from tests.support.assertions import narrow, present
from tests.support.cases import compose_case, with_face_boundary
from tests.support.contexts import CPU64
from tests.support.lbm import OPEN_X_CASE, boundary_of
from tests.support.solvers import fresh_solver_for, steps_from_case_initialize

PAGE = REPO_ROOT / "docs" / "api" / "boundaries.qmd"
BLOCK = re.compile(r"^```python\n(# plugin: (\w+)\n.*?)^```", re.DOTALL | re.MULTILINE)
PLUGIN_TAGS = {
    "lbm_face": "copy_face",
    "finite_volume_face": "stated",
    "finite_volume_expanded": "closed",
}
OUTSIDE_NEURDE = {"typing", "collections", "torch", "pydantic"}
CELLS = 16
STEPS = 4
STATE = (1.1, 0.05, 0.02, 1.2)
TRANSPORTS = ("face_flux", "semi_lagrangian")
Tensor = torch.Tensor


def block_of(name: str) -> str:
    """The text of the plugin block that the page marks ``# plugin: name``."""
    blocks = {found[1]: found[0] for found in BLOCK.findall(PAGE.read_text())}
    return blocks[name]


@pytest.fixture
def plugin() -> Generator[Callable[[str], dict[str, Any]]]:
    """Run a block of the page and take what it registered away after the test."""
    ensure_package_plugins("neurde.solver.lbm.boundaries")
    ensure_package_plugins("neurde.solver.finite_volume.boundaries")
    loaded: list[str] = []

    def load(name: str) -> dict[str, Any]:
        loaded.append(PLUGIN_TAGS[name])
        namespace: dict[str, Any] = {"__name__": f"plugin_{name}"}
        # The page does not import ``annotations`` from ``__future__``, so the block does
        # not inherit it from this file.
        code = compile(
            block_of(name), f"api-boundaries plugin {name}", "exec", dont_inherit=True
        )
        exec(code, namespace)  # noqa: S102
        return namespace

    yield load
    for tag in loaded:
        FACE_CONFIGS.models.pop(tag, None)
        LBM_BOUNDARY_REGISTRY.pop(tag, None)
        FINITE_VOLUME_FACE_REGISTRY.pop(tag, None)


def counting(
    calls: list[str], name: str, original: Callable[..., Any]
) -> Callable[..., Any]:
    """Wrap *original* so that each call appends *name* to *calls*."""

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        calls.append(name)
        return original(*args, **kwargs)

    return wrapper


def public_imports(source: str) -> list[tuple[str, str]]:
    """Every ``(module, name)`` that *source* imports from a Neurde module."""
    found: list[tuple[str, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            roots = {alias.name.split(".")[0] for alias in node.names}
            assert roots <= OUTSIDE_NEURDE | {"neurde"}, roots
            found.extend((alias.name, "") for alias in node.names if "." in alias.name)
        if isinstance(node, ast.ImportFrom):
            assert node.module is not None
            if node.module.split(".")[0] == "neurde":
                found.extend((node.module, alias.name) for alias in node.names)
            else:
                assert node.module.split(".")[0] in OUTSIDE_NEURDE, node.module
    return found


# --------------------------------------------------------------------------- #
# The page: its cells and the names of its blocks
# --------------------------------------------------------------------------- #


def test_the_page_marks_one_block_for_each_plugin() -> None:
    marked = {found[1] for found in BLOCK.findall(PAGE.read_text())}

    assert marked == set(PLUGIN_TAGS)


def test_the_cells_and_the_blocks_import_public_names_only() -> None:
    sources = [*CELL.findall(PAGE.read_text())]
    sources += [found[0] for found in BLOCK.findall(PAGE.read_text())]

    imports = [pair for source in sources for pair in public_imports(source)]

    assert imports
    for module, name in imports:
        assert module in PUBLIC_API or module.split(".")[0] == "neurde", module
        assert module.startswith("neurde.api."), module
        assert name in PUBLIC_API[module], (module, name)


def test_the_cells_say_what_the_page_says() -> None:
    namespace = run_cells(PAGE.read_text(), "api-boundaries")

    assert namespace["listed"] == [(0, "low", "inlet"), (0, "high", "neuman")]
    assert namespace["channel"] == namespace["authored"]
    assert namespace["by_families"] == {
        "lbm": [
            "wall",
            "convective_outflow",
            "characteristic_outflow",
            "riemann_outflow",
            "pressure_outlet",
            "robin",
        ],
        "finite_volume+lbm": ["neuman", "inlet"],
        "finite_volume": [
            "outflow",
            "reflective",
            "fixed_state",
            "fixed_strip",
            "split",
            "moving_mach_shock",
        ],
    }
    assert namespace["two_dimensions"] == ["fixed_strip", "moving_mach_shock", "split"]
    assert namespace["schema_refusals"] == {
        "unknown type": "Value error, unknown boundary face type 'bogus'",
        "misspelt key": "Extra inputs are not permitted",
        "faces on a periodic axis": (
            "Value error, boundary_conditions.x cannot be set when x is periodic"
        ),
        "wall in a split": (
            "Value error, nested face type 'wall' is not one that this block takes"
        ),
    }
    assert namespace["resolved"] == {"x": ("outflow", "reflective")}
    assert set(NESTED_FACE_CONFIGS.models) == {
        "fixed_state",
        "fixed_strip",
        "inlet",
        "moving_mach_shock",
        "outflow",
        "reflective",
        "split",
    }
    assert set(FINITE_VOLUME_FACE_REGISTRY) - set(FACE_CONFIGS.models) == {
        "fixed_velocity",
        "periodic",
    }
    assert namespace["staging"] == {
        "LBM-only face": "x.low type 'wall' is an LBM face BC; not supported for the finite-volume solver",
        "2D face in 1D": (
            "finite-volume solver BC 'split' is not supported for dimension 1. "
            "It needs at least 2 spatial dimensions."
        ),
        "one face of an axis": "boundary_conditions missing x high face",
        "sponge": (
            "x.low states an absorbing sponge, which only the lattice Boltzmann "
            "solver has: the finite-volume step would run without it"
        ),
    }
    ref = narrow(namespace["ref"], DomainFaceRef)
    assert (ref.face.axis, ref.face.side) == (1, "high")
    assert ref.cache_key == "d1_b1"
    wall_refusal = narrow(namespace["wall_refusal"], str)
    assert wall_refusal.startswith("Value error, momentum: free_slip")


# --------------------------------------------------------------------------- #
# The lattice face
# --------------------------------------------------------------------------- #


def lbm_overrides(source_layer: int) -> tuple[str, ...]:
    """The overrides of the minimal compressible case with the plugin face on x high."""
    return (
        "discretization.spatial.grid=[24,24]",
        "++discretization.temporal.grid=5",
        "launch.compile=false",
        *with_face_boundary(
            OPEN_X_CASE, "x", "high", "copy_face", source_layer=source_layer
        ),
    )


def test_the_lattice_face_is_what_a_case_names(plugin) -> None:
    namespace = plugin("lbm_face")

    conditions = BoundaryConditions.model_validate(
        {"x": {"high": {"type": "copy_face", "source_layer": 2}}}
    )

    face = narrow(present(present(conditions.x).high), namespace["CopyFace"])
    assert face.source_layer == 2
    assert face.lbm_kwargs() == {"source_layer": 2}
    assert LBM_BOUNDARY_REGISTRY["copy_face"] is namespace["CopyBoundary"]
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        BoundaryConditions.model_validate(
            {"x": {"high": {"type": "copy_face", "source_layer": 0}}}
        )


def test_the_lattice_face_copies_its_layer_after_each_step(
    plugin, monkeypatch: pytest.MonkeyPatch
) -> None:
    boundary_class = plugin("lbm_face")["CopyBoundary"]
    overrides = lbm_overrides(source_layer=2)
    run_cfg = compose_case(OPEN_X_CASE, overrides)
    solver = fresh_solver_for(OPEN_X_CASE, *overrides)
    seen: list[tuple[dict[str, bool], dict[str, bool]]] = []
    original = boundary_class.__call__

    def copied(fields: Any) -> dict[str, bool]:
        return {
            label: torch.equal(dist[..., -1, :], dist[..., -3, :])
            for label, dist in fields.dists.items()
        }

    def recording(self: Any, solver: Any, fields: Any) -> Any:
        before = copied(fields)
        result = original(self, solver, fields)
        seen.append((before, copied(result)))
        return result

    monkeypatch.setattr(boundary_class, "__call__", recording)

    taken = steps_from_case_initialize(
        solver,
        run_cfg,
        resolve_discretization(run_cfg.simulation.discretization),
        steps=5,
        equilibrium_start=True,
    )

    condition = boundary_of(solver, boundary_class)
    assert condition.source_layer == 2
    assert (list(condition.dimensions), list(condition.boundaries)) == ([0], [1])
    assert taken == 5
    assert len(seen) == 5
    for _, after in seen:
        assert after["F"] and after["G"]
    assert any(not before["F"] for before, _ in seen)


def test_the_finite_volume_solver_refuses_the_lattice_face(plugin) -> None:
    plugin("lbm_face")
    conditions = BoundaryConditions.model_validate(
        {"Periodic": {"axes": ["y"]}, "x": {"high": {"type": "copy_face"}}}
    )

    with pytest.raises(FiniteVolumeBoundaryConditionError, match="copy_face"):
        resolve_finite_volume_axis_map(conditions, spatial_dim=2)


def test_the_lattice_solver_refuses_a_face_with_no_class(plugin) -> None:
    plugin("lbm_face")
    conditions = BoundaryConditions.model_validate(
        {"Periodic": {"axes": ["y"]}, "x": {"high": {"type": "copy_face"}}}
    )
    built = build_domain_boundaries(conditions, n_spatial_dims=2, numeric=CPU64)
    del LBM_BOUNDARY_REGISTRY["copy_face"]

    assert built is not None
    with pytest.raises(ValueError, match="No LBM boundary class is registered"):
        build_domain_boundaries(conditions, n_spatial_dims=2, numeric=CPU64)


def test_a_second_registration_under_one_tag_is_refused(plugin) -> None:
    plugin("lbm_face")
    plugin("finite_volume_face")

    class OtherBoundary(BaseBoundary):
        pass

    class OtherBehaviour(FiniteVolumeFaceBehaviour[BoundaryFace]):
        def ghost_primitives(self, spec, observables, ctx):  # noqa: ANN001, ANN202
            raise NotImplementedError

    class OtherFace(BoundaryFace):
        type: Literal["copy_face"] = "copy_face"

    with pytest.raises(ValueError, match="Duplicate LBM boundary registration"):
        register_lbm_boundary("copy_face")(OtherBoundary)
    with pytest.raises(ValueError, match="Duplicate finite-volume face registration"):
        register_finite_volume_face("stated")(OtherBehaviour)
    with pytest.raises(ValueError, match="already registered"):
        FACE_CONFIGS.register(OtherFace)


# --------------------------------------------------------------------------- #
# The finite-volume faces
# --------------------------------------------------------------------------- #


def finite_volume_run(
    boundary_conditions: BoundaryConditions, transport: str
) -> SolverRunConfig:
    """A 2D finite-volume run written in Python, as the page writes its 1D one."""
    solver = (
        FiniteVolumeSolverConfig(
            cfl=0.5, transport=SemiLagrangianTransportConfig(reconstruction="mp5")
        )
        if transport == "semi_lagrangian"
        else FiniteVolumeSolverConfig(cfl=0.2)
    )
    case = SimulationConfig(
        id="guide_boundaries",
        group=None,
        units="lattice",
        discretization=DiscretizationConfig(
            spatial=SpatialDiscretizationConfig(
                grid=[CELLS, CELLS], length=[float(CELLS)] * 2, unit="-"
            ),
            temporal=TemporalDiscretizationConfig(
                type="adaptive", grid=200, length=0.2, unit="-"
            ),
        ),
        physics=CompressibleFluidsPhysicsConfig(
            parameters=CompressibleFluidsParameters(
                dimension=2, specific_heat_ratio=1.4, dynamic_viscosity=1e-5
            ),
        ),
        lattice=LatticeConfig(type="D2Q16", shifts=[0.0, 0.0], use_static_weights=True),
        solver=solver,
        boundary_conditions=boundary_conditions,
    )
    return SolverRunConfig(simulation=case)


def gas_toward_the_face(x: Tensor, y: Tensor) -> dict[str, Tensor]:
    """A uniform gas that moves toward the low face of x, on the cells of the axes."""
    cells = x[:, None] + y[None, :]
    velocity = torch.zeros(*cells.shape, 2, dtype=cells.dtype)
    velocity[..., 0] = -0.1
    return {
        "density": torch.ones_like(cells),
        "velocity": velocity,
        "temperature": torch.ones_like(cells),
    }


def rollout(low: BoundaryFace, transport: str) -> tuple[dict[str, Tensor], Any]:
    """The observables after a few steps with *low* on x low, and the solver."""
    conditions = BoundaryConditions(
        Periodic={"axes": ["y"]}, x=AxisFaces(low=low, high=OutflowFace())
    )
    run_cfg = finite_volume_run(conditions, transport)
    solver = neurde.build_solver(
        run_cfg,
        logger=NeurdeProcessLog.null("guide"),
        process_config=single_process_config(device="cpu"),
    )
    with torch.no_grad():
        stepped = solver(
            initial_state(solver, run_cfg, gas_toward_the_face),
            pred_length=STEPS,
            save_results=False,
        )
    observables = {
        name: torch.as_tensor(value) for name, value in stepped.observables.items()
    }
    return observables, solver


def same(first: Mapping[str, Tensor], second: Mapping[str, Tensor]) -> bool:
    """Whether two runs hold the same observables, bit for bit."""
    return first.keys() == second.keys() and all(
        torch.equal(first[name], second[name]) for name in first
    )


def stated(namespace: dict[str, Any]) -> BoundaryFace:
    """The face of the page that states the state ``STATE``."""
    density, *velocity, pressure = STATE
    return namespace["StatedFace"](
        density=density, velocity=tuple(velocity), pressure=pressure
    )


def split_of(inner: BoundaryFace) -> SplitFace:
    """A split face with *inner* below the threshold and a slip wall above."""
    return SplitFace.model_validate(
        {
            "type": "split",
            "threshold": 8.0,
            "below_or_equal": inner,
            "above": "reflective",
        }
    )


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_the_stated_face_is_the_ghost_state_that_the_step_uses(
    plugin, monkeypatch: pytest.MonkeyPatch, transport: str
) -> None:
    namespace = plugin("finite_volume_face")
    behaviour = namespace["StatedBehaviour"]
    calls: list[str] = []
    for name in ("ghost_primitives", "ghost_moments", "in_solver_units"):
        monkeypatch.setattr(
            behaviour, name, counting(calls, name, getattr(behaviour, name))
        )

    plugin_run, solver = rollout(stated(namespace), transport)

    built_in, _ = rollout(FixedStateFace(state=STATE), transport)
    open_face, _ = rollout(OutflowFace(), transport)
    assert same(plugin_run, built_in)
    assert not torch.equal(plugin_run["density"], open_face["density"])
    used = "ghost_primitives" if transport == "face_flux" else "ghost_moments"
    assert used in calls
    assert solver.boundary.face(0, "low").type == "stated"


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_the_stated_face_nests_in_a_split_face(plugin, transport: str) -> None:
    namespace = plugin("finite_volume_face")

    nested = rollout(split_of(stated(namespace)), transport)[0]

    built_in = rollout(split_of(FixedStateFace(state=STATE)), transport)[0]
    assert same(nested, built_in)
    assert "stated" in NESTED_FACE_CONFIGS.models


def test_the_stated_face_converts_its_numbers_with_its_own_method(plugin) -> None:
    namespace = plugin("finite_volume_face")
    scales = SolverScales(mass=0.5, velocity=4.0, pressure=8.0, length=0.25, time=2.0)
    conditions = BoundaryConditions.model_validate(
        {
            "x": {
                "low": {
                    "type": "split",
                    "threshold": 4.0,
                    "below_or_equal": {
                        "type": "stated",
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
    moved = narrow(converted.below_or_equal, namespace["StatedFace"])

    assert (moved.density, moved.velocity, moved.pressure) == (1.0, (12.0, 20.0), 56.0)
    assert converted.above == OutflowFace(type="outflow")


def test_the_resolution_checks_the_states_that_the_stated_face_names(plugin) -> None:
    plugin("finite_volume_face")
    conditions = BoundaryConditions.model_validate(
        {
            "x": {
                "low": {
                    "type": "stated",
                    "density": 1.0,
                    "velocity": [0.0],
                    "pressure": 1.0,
                },
                "high": {"type": "neuman"},
            }
        }
    )

    with pytest.raises(ValueError, match=r"'stated': state is \(mass, \*velocity"):
        resolve_finite_volume_axis_map(conditions, spatial_dim=2)


def test_the_stated_face_has_the_strip_style_that_the_page_gives(plugin) -> None:
    namespace = plugin("finite_volume_face")
    face = namespace["StatedFace"](density=1.0, velocity=(0.0, 0.0), pressure=1.0)

    layers = face_overlays({"x": (face, face)}, (4, 5))

    style = namespace["StatedBehaviour"].display
    assert (style.key, style.color) == ("stated", "#8E44AD")
    assert [layer.style for layer in layers] == [style, style]


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_the_expanded_face_resolves_to_a_slip_wall(plugin, transport: str) -> None:
    namespace = plugin("finite_volume_expanded")

    closed, solver = rollout(namespace["ClosedFace"](), transport)

    slip, _ = rollout(ReflectiveFace(), transport)
    assert same(closed, slip)
    assert solver.boundary.face(0, "low").type == "reflective"
    assert "closed" in NESTED_FACE_CONFIGS.models
    assert "closed" in FINITE_VOLUME_FACE_REGISTRY
    open_face, _ = rollout(OutflowFace(), transport)
    assert not torch.equal(closed["density"], open_face["density"])


def test_the_lattice_solver_refuses_a_finite_volume_face(plugin) -> None:
    namespace = plugin("finite_volume_face")
    conditions = BoundaryConditions.model_validate(
        {"Periodic": {"axes": ["y"]}, "x": {"high": stated(namespace)}}
    )

    with pytest.raises(
        ValueError, match="is a finite-volume face BC; not supported for LBM"
    ):
        build_domain_boundaries(conditions, n_spatial_dims=2, numeric=CPU64)


def test_a_block_leaves_nothing_in_the_registries_after_its_test() -> None:
    assert not set(PLUGIN_TAGS.values()) & set(FACE_CONFIGS.models)
    assert not set(PLUGIN_TAGS.values()) & set(LBM_BOUNDARY_REGISTRY)
    assert not set(PLUGIN_TAGS.values()) & set(FINITE_VOLUME_FACE_REGISTRY)
