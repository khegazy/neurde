# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The page ``docs/api/initialization.qmd`` says what its cells and its painter do.

The cells run as in ``test_tutorial_cells``. The recipe of the page is a static block, so
the test takes the block out of the page text and runs it. An ``initializer`` registers
nothing in a global registry: the loader reads the ``Initializer`` objects that a module
holds. The test therefore builds a module from the namespace of the block and leaves
nothing behind. ``initializers_of``, ``initializer_for`` and ``load_initialize`` read that
module, and a cell of the page calls them on a module that it builds in memory.
"""

from __future__ import annotations

import math
import re
import types
from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import pytest
import torch
from neurde.api.boundaries import BoundaryConditions
from neurde.api.core import Fields
from neurde.api.initialization import (
    CaseInitialConditions,
    DoubleShearLayerIC,
    InitialConditions,
    InitializeContext,
    Initializer,
    InitializeResult,
    IsentropicVortexIC,
    RiemannIC,
    RiemannState,
    Verifier,
    initializer,
    initializer_for,
    initializers_of,
    load_initialize,
    paint_observables,
    stage_boundary,
    verifier,
)
from neurde.api.solvers import BaseSolver
from pydantic import ValidationError
from tests.contracts.test_tutorial_cells import API_GUIDES, run_cells
from tests.support.assertions import narrow
from tests.support.finite_volume_solver import finite_volume_solver

PAGE = API_GUIDES / "initialization.qmd"
BLOCK = re.compile(r"^```python\n(# plugin: bump\n.*?)^```", re.DOTALL | re.MULTILINE)
AMPLITUDE = 0.5
WIDTH = 2.0
CELLS = 16
Library = Callable[..., Any]


def plugin_source() -> str:
    """The code of the plugin block of the page."""
    found = BLOCK.findall(PAGE.read_text())
    assert len(found) == 1, "the page holds exactly one plugin block"
    return found[0]


@pytest.fixture(scope="module")
def page() -> dict[str, object]:
    """The namespace that the cells of the page leave."""
    return run_cells(PAGE.read_text(), PAGE.stem)


@pytest.fixture
def recipe() -> dict[str, object]:
    """The namespace that the plugin block of the page leaves."""
    namespace: dict[str, object] = {"__name__": "plugin_bump"}
    source = compile(
        plugin_source(), "api-initialization plugin", "exec", dont_inherit=True
    )
    exec(source, namespace)  # noqa: S102
    return namespace


def group_module(recipe: dict[str, object]) -> types.ModuleType:
    """A module that holds what the block defines, as a group's initialize file does."""
    module = types.ModuleType("group_initialize")
    module.__dict__.update(recipe)
    return module


def bump_run(
    page: dict[str, object], *, cells: tuple[int, ...] = (CELLS,), **block: float
) -> tuple[BaseSolver, Any, InitializeContext]:
    """A run of the page's builder with a ``bump`` case that states *block*."""
    library_run = cast(Library, page["library_run"])
    run = library_run(
        CaseInitialConditions(**block),
        cells=cells,
        lengths=(10.0,) * len(cells) if len(cells) > 1 else (1.0,),
        case_id="bump",
    )
    solver = cast(Library, page["build"])(run)
    return solver, run, InitializeContext.from_run(run)


def test_the_context_holds_what_the_case_states(page: dict[str, object]) -> None:
    ctx = narrow(page["ctx"], InitializeContext)

    assert ctx.case_id == "initial_states_guide"
    assert ctx.group is None
    assert ctx.N_simulations == 1
    assert ctx.require_faces
    assert sorted(ctx.authored_initial_conditions) == ["interface", "left", "right"]


def test_the_riemann_state_paints_the_two_densities_and_a_temperature(
    page: dict[str, object],
) -> None:
    ic = narrow(page["ic"], RiemannIC)
    fields = narrow(page["fields"], Fields)
    density = fields.observables["density"]
    temperature = fields.observables["temperature"]

    assert sorted(fields.observables) == [
        "density",
        "pressure",
        "temperature",
        "velocity",
    ]
    assert tuple(density.shape) == (1, 1, CELLS)
    assert sorted(set(density.flatten().tolist())) == [0.125, 1.0]
    assert density[0, 0, : CELLS // 2].eq(ic.left.density).all()
    assert float(temperature[0, 0, 0]) == pytest.approx(1.0)
    assert float(temperature[0, 0, -1]) == pytest.approx(0.8)


def test_the_refusals_of_the_page_are_the_ones_it_prints(
    page: dict[str, object],
) -> None:
    refusals = cast(dict[str, Callable[[], object]], page["refusals"])
    messages: dict[str, str] = {}
    for name, build_block in refusals.items():
        with pytest.raises(ValidationError) as caught:
            build_block()
        messages[name] = caught.value.errors()[0]["msg"]

    assert messages == {
        "both pressure and temperature": (
            "Value error, a Riemann state states a pressure or a temperature"
        ),
        "interface outside the box": "Input should be less than 1",
        "zero normal": "Value error, a Riemann problem's normal is not the zero vector",
        "unknown key": "Extra inputs are not permitted",
        "steepness below zero": "Input should be greater than 0",
        "vortex with no pressure": (
            "Value error, an isentropic vortex states the density and pressure"
        ),
    }


def test_the_models_have_the_defaults_the_page_names() -> None:
    plain = InitialConditions()
    state = RiemannState(density=1.0, pressure=1.0)
    vortex = IsentropicVortexIC(density=1.0, pressure=1.0, boost=[1.0, 1.0])
    layer = DoubleShearLayerIC.model_validate({"lambda": 80.0, "epsilon": 0.05})

    assert (plain.density, plain.temperature, plain.pressure) == (None, None, None)
    assert (plain.velocity, plain.height) == (None, None)
    assert state.velocity == 0.0
    assert (vortex.strength, vortex.radius) == (5.0, 1.0)
    assert layer.steepness == 80.0
    with pytest.raises(ValidationError):
        setattr(plain, "density", 2.0)  # noqa: B010
    assert CaseInitialConditions(anything=1).model_extra == {"anything": 1}


def test_the_bump_of_the_page_peaks_in_the_middle_cell_of_the_box(
    page: dict[str, object],
) -> None:
    painted = narrow(page["painted"], Fields)
    rho = painted.observables["density"][0, 0]

    assert int(rho.argmax()) == CELLS // 2 - 1
    assert float(rho.max()) == pytest.approx(1.0 + math.exp(-((0.5 / 2.0) ** 2)))
    assert tuple(painted.observables["velocity"].shape) == (1, 2, CELLS)
    assert float(painted.observables["velocity"].abs().max()) == 0.0


def test_the_cell_helpers_name_the_centres_in_two_frames(
    page: dict[str, object],
) -> None:
    centres = narrow(page["x"], torch.Tensor)
    fraction = narrow(page["fraction"], torch.Tensor)
    offset = narrow(page["offset"], torch.Tensor)

    assert centres[:2].tolist() == [0.5 / CELLS, 1.5 / CELLS]
    assert fraction.tolist() == pytest.approx(centres.tolist())
    assert offset[0].item() == pytest.approx(-(CELLS - 1) / 2)
    assert offset[-1].item() == pytest.approx((CELLS - 1) / 2)


def test_paint_observables_refuses_what_the_page_says_it_refuses(
    page: dict[str, object],
) -> None:
    paint_observables = cast(Library, page["paint_observables"])
    wrong = cast(dict[str, Callable[..., object]], page["wrong"])
    messages: dict[str, str] = {}
    for name, observables in wrong.items():
        with pytest.raises(ValueError) as caught:
            paint_observables(page["solver"], page["ctx"], observables)
        messages[name] = str(caught.value)

    assert messages == {
        "temperature and pressure": "state the temperature or the pressure, not both",
        "three velocity components": "velocity has 3 components; the lattice has 2",
        "a density of the wrong shape": (
            "density has spatial shape (8,), but the other fields have (16,)"
        ),
        "a pressure without a density": (
            "a state given as a pressure also gives the density, "
            "which the temperature is made from"
        ),
    }


def test_a_state_in_two_dimensions_receives_one_1d_tensor_for_each_axis(
    page: dict[str, object],
) -> None:
    by_meshgrid = cast(Fields, page["by_meshgrid"])
    by_fractions = cast(Fields, page["by_fractions"])
    density = by_meshgrid.observables["density"]

    assert density.shape == (1, 1, CELLS, CELLS)
    torch.testing.assert_close(density, by_fractions.observables["density"])
    first, last = density[0, 0, 0, 0].item(), density[0, 0, -1, 0].item()
    assert first == pytest.approx(1.0 + 0.1 * 0.5 / CELLS)
    assert last == pytest.approx(1.0 + 0.1 * (CELLS - 0.5) / CELLS)
    assert bool((density == density[..., :1]).all())


def test_a_painter_with_no_model_refuses_a_key_of_its_own_and_names_it(
    page: dict[str, object],
) -> None:
    paint_ambient = narrow(page["paint_ambient"], Initializer)
    solver, ctx = page["solver"], page["ctx"]

    with pytest.raises(ValueError, match="paint_ambient") as caught:
        paint_ambient(cast(Any, solver), cast(InitializeContext, ctx))
    message = str(caught.value)
    assert "case 'initial_states_guide'" in message
    assert "declares no initial_conditions model" in message
    assert "['interface', 'left', 'right']" in message
    assert "['density', 'height', 'pressure', 'temperature', 'velocity']" in message
    assert sorted(cast(Fields, page["ambient"]).observables) == [
        "density",
        "pressure",
        "temperature",
        "velocity",
    ]


def test_the_reference_helpers_follow_the_order_the_page_gives(
    page: dict[str, object],
) -> None:
    gas = cast(dict[str, torch.Tensor], page["gas"])

    assert {name: tuple(value.shape) for name, value in gas.items()} == {
        "density": (CELLS,),
        "velocity": (CELLS, 1),
        "temperature": (CELLS,),
    }
    assert float(gas["velocity"].abs().max()) == 0.0
    assert float(gas["temperature"][0]) == 0.8
    reference_state = cast(Library, page["reference_state"])
    assert reference_state(page["solver"], page["ctx"], "density") == 1.0
    assert reference_state(page["solver"], page["ctx"], "density", stated=2.0) == 2.0
    assert (
        reference_state(page["solver"], page["ctx"], "temperature", default=0.8) == 0.8
    )
    with pytest.raises(ValueError, match=r"needs a reference temperature"):
        reference_state(page["solver"], page["ctx"], "temperature")


def test_the_vortex_paints_the_grid_and_carries_the_boost(
    page: dict[str, object],
) -> None:
    vortex = narrow(page["vortex"], Fields)
    density = vortex.observables["density"]

    assert tuple(density.shape) == (1, 1, CELLS, CELLS)
    assert float(density.max()) == pytest.approx(1.0, abs=1e-6)
    assert float(density.min()) < 0.6
    assert float(vortex.observables["velocity"][0, 0].mean()) == pytest.approx(
        1.0, abs=1e-4
    )


def test_initial_state_stages_the_boundary_and_the_run_steps(
    page: dict[str, object],
) -> None:
    stepped = narrow(page["stepped"], Fields)
    final = stepped.observables["density"]

    assert sorted(
        finite_volume_solver(narrow(page["solver"], BaseSolver)).boundary.faces
    ) == ["x"]
    assert int(stepped.observables["time_index"]) == 20
    assert bool(torch.isfinite(final).all())
    assert float(final.min()) > 0.0


def test_a_case_with_no_group_cannot_use_run_initialize(
    page: dict[str, object],
) -> None:
    run_initialize = cast(Library, page["run_initialize"])

    with pytest.raises(ValueError, match="has no group"):
        run_initialize(page["solver"], page["run_cfg"], None)


def test_the_recipe_registers_both_case_ids_on_one_initializer(
    recipe: dict[str, object],
) -> None:
    bump = narrow(recipe["bump"], Initializer)
    registered = initializers_of(group_module(recipe))

    assert bump.cases == ("bump", "bump_fine")
    assert bump.initial_conditions is recipe["BumpIC"]
    assert issubclass(narrow(recipe["BumpIC"], type), InitialConditions)
    assert registered == {"bump": bump, "bump_fine": bump}
    assert initializer_for(group_module(recipe), "bump_fine") is bump
    with pytest.raises(ValueError, match=r"registers no initializer for case 'typo'"):
        initializer_for(group_module(recipe), "typo")


def test_the_recipe_paints_a_bump_that_falls_to_one_over_e_at_the_width(
    page: dict[str, object], recipe: dict[str, object]
) -> None:
    bump = narrow(recipe["bump"], Initializer)
    solver, _, ctx = bump_run(page, amplitude=AMPLITUDE, width=WIDTH)

    result = bump(finite_volume_solver(solver), ctx)

    rho = result.fields.observables["density"][0, 0]
    assert isinstance(result, InitializeResult)
    assert result.population_corrector is None
    offsets = torch.arange(CELLS, dtype=rho.dtype) - (CELLS - 1) / 2
    expected = 1.0 + AMPLITUDE * torch.exp(-(offsets**2) / WIDTH**2)
    torch.testing.assert_close(rho, expected)
    assert float(rho[CELLS // 2 - 1]) - 1.0 > AMPLITUDE * math.exp(-1.0)


def test_the_recipe_takes_amplitude_by_default_and_runs_in_two_dimensions(
    page: dict[str, object], recipe: dict[str, object]
) -> None:
    bump = narrow(recipe["bump"], Initializer)
    solver, _, ctx = bump_run(page, cells=(CELLS, CELLS), width=WIDTH)

    rho = bump(finite_volume_solver(solver), ctx).fields.observables["density"]

    assert tuple(rho.shape) == (1, 1, CELLS, CELLS)
    peak = 1.0 + AMPLITUDE * math.exp(-2 * 0.5**2 / WIDTH**2)
    assert float(rho.max()) == pytest.approx(peak)


def test_the_recipe_refuses_a_block_that_its_model_does_not_declare(
    page: dict[str, object], recipe: dict[str, object]
) -> None:
    bump = narrow(recipe["bump"], Initializer)
    solver, _, ctx = bump_run(page, amplitude=AMPLITUDE, width=WIDTH)
    solver = finite_volume_solver(solver)

    for authored, text in (
        ({"amplitude": 1.0}, "width"),
        ({"width": 1.0, "ampitude": 1.0}, "ampitude"),
        ({"width": 1.0, "amplitude": -1.0}, "amplitude"),
        ({"width": 0.0}, "width"),
    ):
        bad = replace(ctx, authored_initial_conditions=authored)
        with pytest.raises(ValueError, match=rf"(?s)case 'bump'.*{text}"):
            bump(solver, bad)


def test_the_loader_function_names_the_ids_that_the_module_serves(
    page: dict[str, object], recipe: dict[str, object]
) -> None:
    solver, _, ctx = bump_run(page, amplitude=AMPLITUDE, width=WIDTH)
    other = replace(ctx, case_id="typo")

    with pytest.raises(
        ValueError, match=r"registers no initializer for case 'typo'"
    ) as caught:
        load_initialize(group_module(recipe))(finite_volume_solver(solver), other)
    assert "['bump', 'bump_fine']" in str(caught.value)


def test_the_loader_runs_the_recipe_and_stages_the_boundary(
    page: dict[str, object], recipe: dict[str, object]
) -> None:
    solver, _, ctx = bump_run(page, amplitude=AMPLITUDE, width=WIDTH)
    solver = finite_volume_solver(solver)
    assert not solver.boundary.faces

    result = load_initialize(group_module(recipe))(solver, ctx)

    assert sorted(solver.boundary.faces) == ["x"]
    with torch.no_grad():
        stepped = solver(result.fields, pred_length=5, save_results=False)
    assert int(stepped.observables["time_index"]) == 5
    assert bool(torch.isfinite(stepped.observables["density"]).all())


def test_the_loader_cell_reads_a_module_that_it_builds_in_memory(
    page: dict[str, object],
) -> None:
    paint_ambient = narrow(page["paint_ambient"], Initializer)
    group = narrow(page["group"], types.ModuleType)
    clash = narrow(page["clash"], types.ModuleType)
    solver = cast(Any, page["loaded_solver"])
    loaded = narrow(page["loaded"], InitializeResult)

    assert initializers_of(group) == {"initial_states_guide": paint_ambient}
    assert initializer_for(group, "initial_states_guide") is paint_ambient
    with pytest.raises(ValueError, match=r"registers no initializer for case 'typo'"):
        initializer_for(group, "typo")
    with pytest.raises(ValueError, match=r"has two initializers .*paint_again"):
        initializers_of(clash)
    assert sorted(solver.boundary.faces) == ["x"]
    assert sorted(loaded.fields.observables) == [
        "density",
        "pressure",
        "temperature",
        "velocity",
    ]
    assert loaded.population_corrector is None


def test_for_cases_serves_other_ids_with_the_same_painter_and_model(
    recipe: dict[str, object],
) -> None:
    bump = narrow(recipe["bump"], Initializer)

    again = bump.for_cases("elsewhere")

    assert again.cases == ("elsewhere",)
    assert again.paint is bump.paint
    assert again.initial_conditions is bump.initial_conditions
    assert bump.validate({"width": 3.0}, case="bump").width == 3.0


def test_the_stage_cell_stages_what_the_painter_leaves_alone(
    page: dict[str, object],
) -> None:
    painted = narrow(page["painted_only"], Fields)
    solver = cast(Any, page["staged_solver"])

    assert page["returned"] is painted
    assert sorted(solver.boundary.faces) == ["x"]


def test_a_script_stages_the_boundary_of_a_painter_that_it_calls_itself(
    page: dict[str, object], recipe: dict[str, object]
) -> None:
    bump = narrow(recipe["bump"], Initializer)
    solver, _, ctx = bump_run(page, amplitude=AMPLITUDE, width=WIDTH)
    solver = finite_volume_solver(solver)

    result = bump(solver, ctx)

    assert not solver.boundary.faces
    assert stage_boundary(result.fields, ctx, solver=solver) is result.fields
    assert sorted(solver.boundary.faces) == ["x"]
    with torch.no_grad():
        stepped = solver(result.fields, pred_length=5, save_results=False)
    assert int(stepped.observables["time_index"]) == 5


def test_a_finite_volume_run_with_no_boundary_conditions_cannot_stage_a_boundary(
    page: dict[str, object],
) -> None:
    solver, _, ctx = bump_run(page, amplitude=AMPLITUDE, width=WIDTH)
    solver = finite_volume_solver(solver)
    bare = replace(ctx, boundary_conditions=BoundaryConditions())
    fields = paint_observables(solver, ctx, cast(Library, page["bump"]))

    with pytest.raises(ValueError, match="non-empty mapping"):
        stage_boundary(fields, bare, solver=solver)


def test_a_corrector_and_a_parameters_hook_register_once() -> None:
    @initializer("one")
    def paint(solver: object, ctx: object) -> Fields:
        raise AssertionError("not painted")

    corrector = paint.population_corrector(lambda solver, observables, ic: {})
    calculator = paint.parameters(lambda ctx: None)

    assert paint.corrector is corrector
    assert paint.parameters_calculator is calculator
    with pytest.raises(ValueError, match="already have a population corrector"):
        paint.population_corrector(lambda solver, observables, ic: {})
    with pytest.raises(ValueError, match="already have a parameters calculator"):
        paint.parameters(lambda ctx: None)


def test_a_painter_that_returns_neither_fields_nor_a_result_is_refused(
    page: dict[str, object],
) -> None:
    @initializer("bump")
    def paint(solver: object, ctx: object) -> Fields:
        return cast(Fields, {"density": 1.0})

    solver, _, ctx = bump_run(page)

    with pytest.raises(TypeError, match="returns Fields or InitializeResult, got dict"):
        paint(finite_volume_solver(solver), ctx)


def test_a_verifier_calls_the_function_it_registers() -> None:
    seen: list[object] = []

    @verifier("one", "two")
    def verify(solver: object, cfg: object, *, dim: int, artifacts: object) -> dict:
        seen.append((solver, cfg, dim, artifacts))
        return {"ok": True}

    assert isinstance(verify, Verifier)
    assert verify.cases == ("one", "two")
    call = cast(Library, verify)
    assert call("s", "c", dim=2, artifacts="a") == {"ok": True}
    assert seen == [("s", "c", 2, "a")]
    with pytest.raises(ValueError, match="at least one case id"):
        Verifier((), lambda *args, **kwargs: {})
