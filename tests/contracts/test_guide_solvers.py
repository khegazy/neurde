# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The page ``docs/api/solvers.qmd`` says what its cells and its plugins do.

The cells run as in ``test_tutorial_cells``. The two plugin recipes of the page are static
blocks, so the test takes each block out of the page text and runs it, with the clean-up that
a plugin test needs: a plugin left in the registries would stay for the rest of the session.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import neurde
import pytest
import torch
from neurde.api.boundaries import (
    BoundaryConditions,
    CharacteristicOutflowFace,
    PeriodicAxes,
)
from neurde.api.config import (
    DiscretizationConfig,
    LatticeConfig,
    SimulationConfig,
    SolverRunConfig,
    SpatialDiscretizationConfig,
    TemporalDiscretizationConfig,
    Variants,
)
from neurde.api.physics import (
    CompressibleFluidsParameters,
    CompressibleFluidsPhysicsConfig,
)
from neurde.api.runtime import NeurdeProcessLog, single_process_config
from neurde.api.solvers import (
    LIMITER_CLASSES,
    RECONSTRUCTIONS,
    SOLVER_CONFIGS,
    SOLVER_REGISTRY,
    SURROGATE_MODEL_CONFIGS,
    SURROGATE_MODEL_REGISTRY,
    TABLEAUX,
    BaseSolver,
    ButcherTableau,
    DugksTransportConfig,
    FiniteVolumeSolverConfig,
    KineticSolver,
    LBMSolver,
    LBMSolverConfig,
    Reconstruction,
    RolloutControl,
    SemiLagrangianTransportConfig,
    SlopeLimiter,
    SolverConfigBase,
    SurrogateSolver,
    SurrogateSolverConfig,
    build_reconstruction,
    get_solver_class,
    get_surrogate_model_class,
    register_reconstruction,
    register_solver,
    register_surrogate_model,
    register_tableau,
    resolve_tableau,
    rk_step,
)
from neurde.public import PUBLIC_API
from pydantic import ValidationError
from tests.contracts.test_tutorial_cells import API_GUIDES, run_cells
from tests.support.assertions import narrow
from tests.support.finite_volume_solver import finite_volume_solver

PAGE = API_GUIDES / "solvers.qmd"
SCHEME_TAG = "donor"
LIMITER_TAG = "half_minmod"
NETWORK_TAG = "persistence"
TABLEAU_TAG = "ralston"
StepBump = Callable[..., tuple[BaseSolver, Any, Any, dict[str, float]]]


def plugin_source(tag: str) -> str:
    """The code of the plugin block of the page that is marked *tag*."""
    block = re.compile(
        rf"^```python\n(# plugin: {tag}\n.*?)^```", re.DOTALL | re.MULTILINE
    )
    found = block.findall(PAGE.read_text())
    assert len(found) == 1, f"the page holds exactly one {tag} block"
    return found[0]


@contextmanager
def registered_plugin(tag: str) -> Generator[dict[str, object]]:
    """Run a plugin block of the page, and take what it registered away after."""
    namespace: dict[str, object] = {"__name__": f"plugin_{tag}"}
    try:
        source = compile(
            plugin_source(tag), f"api-solvers {tag}", "exec", dont_inherit=True
        )
        exec(source, namespace)  # noqa: S102
        yield namespace
    finally:
        RECONSTRUCTIONS.pop(SCHEME_TAG, None)
        LIMITER_CLASSES.pop(LIMITER_TAG, None)
        TABLEAUX.pop(TABLEAU_TAG, None)
        SURROGATE_MODEL_CONFIGS.models.pop(NETWORK_TAG, None)
        SURROGATE_MODEL_REGISTRY.pop(NETWORK_TAG, None)


@pytest.fixture(scope="module")
def page() -> dict[str, object]:
    """The namespace that the cells of the page leave."""
    return run_cells(PAGE.read_text(), PAGE.stem)


@pytest.fixture
def schemes() -> Iterator[dict[str, object]]:
    """The scheme and the limiter of the page, registered for one test."""
    with registered_plugin("schemes") as namespace:
        yield namespace


@pytest.fixture
def tableau() -> Iterator[dict[str, object]]:
    """The tableau of the page, registered for one test."""
    with registered_plugin("tableau") as namespace:
        yield namespace


@pytest.fixture
def surrogate() -> Iterator[dict[str, object]]:
    """The network of the page, registered for one test."""
    with registered_plugin("surrogate") as namespace:
        yield namespace


def stepped_peak(
    page: dict[str, object], config: FiniteVolumeSolverConfig
) -> tuple[BaseSolver, float, float]:
    """The solver, the peak density and the mass drift of a run of the page."""
    step_bump = cast(StepBump, page["step_bump"])
    solver, stepped, _, metrics = step_bump(config)
    peak = float(stepped.observables["density"].max())
    return solver, peak, metrics["conservation/mass_rel_drift_from_t0"]


def test_the_page_lists_every_name_of_the_module_in_a_table_row() -> None:
    text = PAGE.read_text()
    rows = [line for line in text.splitlines() if line.startswith("| `")]
    named = {name for row in rows for name in re.findall(r"^\| `(\w+)`", row)}

    assert named == set(PUBLIC_API["neurde.api.solvers"])
    assert len(named) == 78


def test_the_registries_hold_what_the_tables_say(page: dict[str, object]) -> None:
    del page
    schemes = {"parabolic3", "mp5", "mp7", "mp9", "teno5", "teno6", "teno7", "teno8"}
    thinc = {"teno5thinc", "teno6thinc", "teno8thinc"}

    assert schemes | thinc <= set(RECONSTRUCTIONS)
    assert {"minmod", "van_leer", "mc", "superbee", "sweby"} <= set(LIMITER_CLASSES)
    assert {"euler", "midpoint", "heun", "rk4"} <= set(TABLEAUX)
    assert {"lbm", "finite_volume", "surrogate"} <= set(SOLVER_CONFIGS.models)
    assert {"fno", "block_cnn"} <= set(SURROGATE_MODEL_CONFIGS.models)
    assert isinstance(SOLVER_CONFIGS, Variants)
    assert isinstance(SURROGATE_MODEL_CONFIGS, Variants)
    assert {"lbm", "finite_volume", "surrogate"} <= set(SOLVER_REGISTRY)


def test_a_finite_volume_block_defaults_to_the_dugks_transport_and_the_mp5_scheme(
    page: dict[str, object],
) -> None:
    finite_volume = narrow(page["finite_volume"], FiniteVolumeSolverConfig)
    flux_read = narrow(page["flux_read"], FiniteVolumeSolverConfig)

    transport = narrow(finite_volume.transport, DugksTransportConfig)
    assert transport.reconstruction.scheme == "mp5"
    assert transport.reconstruction.limiter == "van_leer"
    read = narrow(flux_read.transport, SemiLagrangianTransportConfig)
    assert (read.reconstruction, read.limiter) == ("parabolic3", "k3_tvd")


def test_the_refusals_of_the_page_are_the_ones_it_prints(
    page: dict[str, object],
) -> None:
    refusals = cast(dict[str, Callable[[], object]], page["refusals"])
    messages: dict[str, str] = {}
    for name, build in refusals.items():
        with pytest.raises(ValidationError) as caught:
            build()
        messages[name] = caught.value.errors()[0]["msg"]

    assert messages["finite_volume without cfl"] == "Field required"
    assert messages["lbm with a cfl"] == "Extra inputs are not permitted"
    assert "unknown solver type 'spectral'" in messages["unknown solver"]
    assert "does not match any of the expected tags" in messages["unknown transport"]
    assert messages["dugks key on semi-Lagrangian"] == "Extra inputs are not permitted"
    assert "at most one cell a step" in messages["semi-Lagrangian cfl"]
    assert "('parabolic3'), not 'mp5'" in messages["k3 limiter on mp5"]
    assert "has degree 3 or 5, got 2" in messages["bspline degree 2"]
    assert "convolves 2 spatial axes, got n_dim 3" in messages["block_cnn on 3 axes"]


def test_a_profile_is_the_polynomial_that_the_scheme_reads_from_the_averages(
    page: dict[str, object],
) -> None:
    parabola = cast(Any, page["parabola"])
    c0, c1, c2 = 0.7, -1.3, 0.9

    assert float(parabola.slope) == pytest.approx(c1)
    assert float(parabola.curvature) == pytest.approx(c2)
    for x in (-0.5, -0.1, 0.3, 0.5):
        assert float(parabola.at(x)) == pytest.approx(c0 + c1 * x + c2 * x * x)
    assert float(parabola.integral(-0.5, 0.5)) == pytest.approx(c0 + c2 / 12.0)
    assert float(
        cast(Any, page["stepped_profile"]).integral(-0.5, 0.5)
    ) == pytest.approx(0.4, rel=1e-6)
    assert page["slopes"] == {
        "mc": 2.0,
        "minmod": 1.0,
        "superbee": 2.0,
        "sweby": 1.5,
        "van_leer": 1.5,
    }


def test_the_three_runs_of_the_page_keep_their_mass_and_use_the_finite_volume_solver(
    page: dict[str, object],
) -> None:
    runs = cast(dict[str, tuple[BaseSolver, Any, Any, dict[str, float]]], page["runs"])

    assert list(runs) == ["dugks mp5", "dugks van_leer", "semi-Lagrangian"]
    for solver, stepped, monitor, metrics in runs.values():
        assert type(solver) is get_solver_class(FiniteVolumeSolverConfig(cfl=0.2))
        assert SOLVER_REGISTRY["finite_volume"] is type(solver)
        assert isinstance(solver, KineticSolver)
        assert isinstance(solver, BaseSolver)
        assert not isinstance(solver, LBMSolver)
        assert solver.name == "finite_volume"
        assert int(stepped.observables["time_index"]) == 5
        assert metrics["conservation/mass_rel_drift_from_t0"] < 1e-12
        assert monitor.ledger.samples == 1
        assert monitor.ledger.violations == 0
    times = [float(run[1].observables["time"]) for run in runs.values()]
    assert times[0] == pytest.approx(times[1], rel=1e-3)
    assert times[2] > 2.0 * times[0]
    peaks = [float(run[1].observables["density"].max()) for run in runs.values()]
    assert peaks[1] < peaks[0]


def test_the_rollout_control_refuses_a_step_count_it_does_not_have() -> None:
    with pytest.raises(ValueError, match="no pred_length"):
        RolloutControl(pred_length=None).effective_pred_length()


def test_an_unknown_scheme_fails_when_the_solver_builds(
    page: dict[str, object],
) -> None:
    dugks = cast(Callable[[str], FiniteVolumeSolverConfig], page["dugks"])

    config = dugks("weno9")
    assert (
        narrow(config.transport, DugksTransportConfig).reconstruction.scheme == "weno9"
    )
    with pytest.raises(ValueError, match="reconstruction must be one of"):
        stepped_peak(page, config)


def test_get_solver_class_returns_the_class_that_the_type_of_a_block_names() -> None:
    network = SurrogateSolverConfig.model_validate(
        {
            "model": {
                "type": "fno",
                "n_dim": 2,
                "channels": 4,
                "observables": ["density"],
            }
        }
    )

    assert get_solver_class(LBMSolverConfig()) is LBMSolver
    assert get_solver_class(network) is get_surrogate_model_class("fno")
    finite_volume_class = get_solver_class(FiniteVolumeSolverConfig(cfl=0.2))
    assert issubclass(finite_volume_class, KineticSolver)
    assert finite_volume_class.name == "finite_volume"
    assert SOLVER_REGISTRY["finite_volume"] is finite_volume_class
    with pytest.raises(ValueError, match="Unknown solver type 'spectral'") as caught:
        get_solver_class(SolverConfigBase(type="spectral"))
    assert "the registered ones are ['finite_volume', 'lbm', 'surrogate']" in str(
        caught.value
    )
    assert "neurde.plugins" in str(caught.value)


def test_get_surrogate_model_class_loads_the_built_in_networks_and_refuses_an_unknown_name(
    page: dict[str, object],
) -> None:
    del page
    fno = get_surrogate_model_class("fno")

    assert issubclass(fno, SurrogateSolver)
    assert SURROGATE_MODEL_REGISTRY["fno"] is fno
    assert {"block_cnn", "cno", "fno", "kinetic_transformer", "unet"} <= set(
        SURROGATE_MODEL_REGISTRY
    )
    assert (
        get_surrogate_model_class("block_cnn") is SURROGATE_MODEL_REGISTRY["block_cnn"]
    )
    with pytest.raises(ValueError, match="Unknown surrogate model 'swin'") as caught:
        get_surrogate_model_class("swin")
    assert (
        "the registered ones are ['block_cnn', 'cno', 'fno', 'kinetic_transformer', "
        "'transformer', 'unet']" in str(caught.value)
    )
    assert "`plugins:`" in str(caught.value)


def test_build_reconstruction_gives_a_scheme_a_limiter_or_a_form_by_name() -> None:
    van_leer = build_reconstruction("van_leer")

    assert build_reconstruction("mp5") is RECONSTRUCTIONS["mp5"]
    assert "van_leer" not in RECONSTRUCTIONS
    assert (type(van_leer).__name__, van_leer.radius) == ("SlopeReconstruction", 1)
    assert build_reconstruction("teno9").radius == 4
    with pytest.raises(ValueError, match="reconstruction must be one of"):
        build_reconstruction("weno9")


def test_rk_step_converges_at_the_order_of_its_tableau() -> None:
    exact = math.exp(-1.0)

    def error(tableau: str | ButcherTableau, steps: int) -> float:
        state = torch.tensor([1.0], dtype=torch.float64)
        for _ in range(steps):
            state = rk_step(state, lambda y: -y, 1.0 / steps, tableau)
        return abs(float(state) - exact)

    for name, order in (("euler", 1), ("midpoint", 2), ("heun", 2), ("rk4", 4)):
        assert error(name, 10) / error(name, 20) == pytest.approx(2.0**order, rel=0.2)
    assert error(TABLEAUX["rk4"], 10) == error("rk4", 10)
    assert error("RK4", 10) == error("rk4", 10)


def test_resolve_tableau_lowercases_a_name_and_passes_a_tableau_through() -> None:
    rk4 = TABLEAUX["rk4"]

    assert resolve_tableau("RK4") is rk4
    assert resolve_tableau(rk4) is rk4
    with pytest.raises(ValueError, match="RK tableau must be one of"):
        resolve_tableau("rk5")


def test_a_fresh_interpreter_fills_the_surrogate_registry_and_leaves_the_solver_one_lazy() -> (
    None
):
    probe = (
        "import json, neurde.api.solvers as m;"
        "before = sorted(m.SOLVER_REGISTRY);"
        "models = sorted(m.SURROGATE_MODEL_REGISTRY);"
        "m.get_solver_class(m.FiniteVolumeSolverConfig(cfl=0.2));"
        "print(json.dumps([before, models, sorted(m.SOLVER_REGISTRY), sorted(m.TABLEAUX)]))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
        check=True,
    )

    before, models, after, tableaux = json.loads(result.stdout)
    assert "finite_volume" not in before
    assert models == [
        "block_cnn",
        "cno",
        "fno",
        "kinetic_transformer",
        "transformer",
        "unet",
    ]
    assert "finite_volume" in after
    assert tableaux == [
        "euler",
        "heun",
        "lobatto_iiic_2",
        "midpoint",
        "radau_iia_2",
        "rk4",
    ]


def test_a_model_keeps_the_name_of_its_family_when_it_registers_under_its_type(
    surrogate: dict[str, object],
) -> None:
    network = narrow(surrogate["Persistence"], type)

    assert (
        get_solver_class(
            SurrogateSolverConfig.model_validate(
                {"model": {"type": NETWORK_TAG, "observables": ["density"]}}
            )
        )
        is network
    )
    assert SURROGATE_MODEL_REGISTRY[NETWORK_TAG] is network
    assert network.name == SurrogateSolver.name == "surrogate"
    assert get_surrogate_model_class("fno").name == "surrogate"


def test_a_second_class_under_a_registered_solver_tag_is_refused() -> None:
    with pytest.raises(
        ValueError, match="Solver name 'finite_volume' is already registered"
    ):
        register_solver("finite_volume")(type("Other", (KineticSolver,), {}))


def test_register_solver_sets_the_name_and_accepts_the_same_class_twice() -> None:
    class Mine(SurrogateSolver):
        pass

    class Another(SurrogateSolver):
        pass

    try:
        assert register_solver("mine_for_page")(Mine) is Mine
        assert register_solver("mine_for_page")(Mine) is Mine
        assert Mine.name == "mine_for_page"
        assert SOLVER_REGISTRY["mine_for_page"] is Mine
        with pytest.raises(ValueError, match="already registered"):
            register_solver("mine_for_page")(Another)
    finally:
        SOLVER_REGISTRY.pop("mine_for_page", None)


def test_the_two_open_blocks_take_a_config_model_through_register() -> None:
    assert issubclass(FiniteVolumeSolverConfig, SolverConfigBase)
    assert SOLVER_CONFIGS.models["finite_volume"] is FiniteVolumeSolverConfig
    assert hasattr(SOLVER_CONFIGS, "register")
    assert hasattr(SURROGATE_MODEL_CONFIGS, "register")


def test_the_scheme_block_registers_a_scheme_and_a_limiter_by_name(
    schemes: dict[str, object],
) -> None:
    donor = RECONSTRUCTIONS[SCHEME_TAG]
    limiter = LIMITER_CLASSES[LIMITER_TAG]

    assert type(donor) is schemes["Donor"]
    assert isinstance(donor, Reconstruction)
    assert (donor.name, donor.radius) == (SCHEME_TAG, 1)
    assert limiter is schemes["HalfMinmodLimiter"]
    assert issubclass(limiter, SlopeLimiter)
    assert build_reconstruction(LIMITER_TAG).radius == 1
    assert register_reconstruction(SCHEME_TAG, donor) is donor


def test_the_donor_scheme_keeps_the_average_and_refuses_a_window_of_the_wrong_width(
    schemes: dict[str, object],
) -> None:
    del schemes
    donor = RECONSTRUCTIONS[SCHEME_TAG]
    cells = [torch.tensor([v]) for v in (1.0, 2.0, 4.0)]

    profile = donor.profile(cells)

    assert float(profile.mean) == 2.0
    assert float(profile.slope) == 0.0
    assert float(profile.integral(-0.5, 0.5)) == 2.0
    with pytest.raises(ValueError, match="donor reads 3 cells, got 2"):
        donor.profile(cells[:2])


def test_the_half_minmod_limiter_takes_half_the_smaller_slope_where_they_agree(
    schemes: dict[str, object],
) -> None:
    del schemes
    limiter = LIMITER_CLASSES[LIMITER_TAG]()

    def limited(a: float, b: float) -> float:
        return float(limiter.limit(torch.tensor([a]), torch.tensor([b])))

    assert limited(1.0, 3.0) == 0.5
    assert limited(-2.0, -1.0) == -0.5
    assert limited(1.0, -1.0) == 0.0


@pytest.mark.parametrize("tag", [SCHEME_TAG, LIMITER_TAG])
def test_the_scheme_that_the_page_registers_runs_under_both_transports(
    page: dict[str, object], schemes: dict[str, object], tag: str
) -> None:
    del schemes
    dugks = cast(Callable[[str], FiniteVolumeSolverConfig], page["dugks"])
    _, peak_mp5, _ = stepped_peak(page, dugks("mp5"))
    flux_read = FiniteVolumeSolverConfig(
        cfl=0.5, transport=SemiLagrangianTransportConfig(reconstruction=tag)
    )
    default_flux = FiniteVolumeSolverConfig(
        cfl=0.5, transport=SemiLagrangianTransportConfig()
    )

    face_sim, face_peak, face_drift = stepped_peak(page, dugks(tag))
    read_sim, read_peak, read_drift = stepped_peak(page, flux_read)
    _, read_peak_mp5, _ = stepped_peak(page, default_flux)

    face_transport = cast(Any, finite_volume_solver(face_sim).transport)
    read_transport = cast(Any, finite_volume_solver(read_sim).transport)
    assert face_transport.face_pass.reconstruction.name == tag
    assert read_transport.flux_read.reconstruction.name == tag
    assert face_peak < peak_mp5
    assert read_peak < read_peak_mp5
    assert face_drift < 1e-12
    assert read_drift < 1e-12


def test_the_scheme_block_leaves_no_trace_once_it_is_taken_away() -> None:
    with registered_plugin("schemes"):
        assert SCHEME_TAG in RECONSTRUCTIONS
        assert LIMITER_TAG in LIMITER_CLASSES

    assert SCHEME_TAG not in RECONSTRUCTIONS
    assert LIMITER_TAG not in LIMITER_CLASSES
    with pytest.raises(ValueError, match="reconstruction must be one of"):
        build_reconstruction(SCHEME_TAG)


def test_the_tableau_block_registers_a_tableau_that_rk_step_selects_by_name(
    tableau: dict[str, object],
) -> None:
    del tableau
    ralston = TABLEAUX[TABLEAU_TAG]

    def error(steps: int) -> float:
        state = torch.tensor([1.0], dtype=torch.float64)
        for _ in range(steps):
            state = rk_step(state, lambda y: -y, 1.0 / steps, TABLEAU_TAG.upper())
        return abs(float(state) - math.exp(-1.0))

    assert resolve_tableau(TABLEAU_TAG) is ralston
    assert ralston.stages == 2
    assert error(10) / error(20) == pytest.approx(4.0, rel=0.1)
    with pytest.raises(ValueError, match="already registered"):
        register_tableau(TABLEAU_TAG, ButcherTableau(A=((0.0,),), b=(1.0,), c=(0.0,)))


def test_no_key_of_a_case_selects_a_tableau_by_name(tableau: dict[str, object]) -> None:
    del tableau

    assert TABLEAU_TAG in TABLEAUX
    assert CharacteristicOutflowFace(advance="rk4").advance == "rk4"
    assert CharacteristicOutflowFace().advance == "euler"
    with pytest.raises(ValidationError) as caught:
        CharacteristicOutflowFace.model_validate({"advance": TABLEAU_TAG})
    assert "Input should be 'euler' or 'rk4'" in str(caught.value)


def test_the_tableau_block_leaves_no_trace_once_it_is_taken_away() -> None:
    with registered_plugin("tableau"):
        assert TABLEAU_TAG in TABLEAUX

    assert TABLEAU_TAG not in TABLEAUX
    with pytest.raises(ValueError, match="RK tableau must be one of"):
        resolve_tableau(TABLEAU_TAG)


def persistence_run(network: dict[str, object]) -> SolverRunConfig:
    """A periodic 8 by 8 compressible case whose solver is the surrogate *network*."""
    case = SimulationConfig(
        id="solvers_guide_surrogate",
        group=None,
        units="lattice",
        discretization=DiscretizationConfig(
            spatial=SpatialDiscretizationConfig(
                grid=[8, 8], length=[8.0, 8.0], unit="-"
            ),
            temporal=TemporalDiscretizationConfig(
                type="provided", grid=10, length=10.0, unit="-"
            ),
        ),
        physics=CompressibleFluidsPhysicsConfig(
            parameters=CompressibleFluidsParameters(
                dimension=2, specific_heat_ratio=1.4, dynamic_viscosity=1e-5
            )
        ),
        lattice=LatticeConfig(type="D2Q9", shifts=[0.0, 0.0]),
        solver=SurrogateSolverConfig.model_validate({"model": network}),
        boundary_conditions=BoundaryConditions(Periodic=PeriodicAxes(axes=["x", "y"])),
    )
    return SolverRunConfig(simulation=case)


def test_the_surrogate_block_registers_one_tag_in_both_registries(
    surrogate: dict[str, object],
) -> None:
    config = narrow(surrogate["PersistenceConfig"], type)
    network = narrow(surrogate["Persistence"], type)

    assert SURROGATE_MODEL_CONFIGS.models[NETWORK_TAG] is config
    assert SURROGATE_MODEL_REGISTRY[NETWORK_TAG] is network
    assert get_surrogate_model_class(NETWORK_TAG) is network
    assert issubclass(network, SurrogateSolver)
    solver = SurrogateSolverConfig.model_validate(
        {"model": {"type": NETWORK_TAG, "observables": ["density"]}}
    )
    assert type(solver.model) is config
    with pytest.raises(ValidationError) as caught:
        SurrogateSolverConfig.model_validate(
            {"model": {"type": NETWORK_TAG, "observables": ["density"], "depth": 3}}
        )
    assert caught.value.errors()[0]["msg"] == "Extra inputs are not permitted"


def test_the_solver_builds_the_network_that_a_case_names(
    surrogate: dict[str, object],
) -> None:
    network = narrow(surrogate["Persistence"], type)
    run_cfg = persistence_run(
        {"type": NETWORK_TAG, "observables": ["density", "velocity"]}
    )

    solver = neurde.build_solver(
        run_cfg,
        logger=NeurdeProcessLog.null("test.guide.solvers"),
        process_config=single_process_config(device="cpu"),
    )

    assert type(solver) is network
    assert isinstance(solver, SurrogateSolver)
    assert not isinstance(solver, KineticSolver)
    assert solver.model_config["observables"] == ["density", "velocity"]
    assert {"block_cnn", "fno", NETWORK_TAG} <= set(SURROGATE_MODEL_REGISTRY)
    sentinel = object()
    assert solver.predict(sentinel) is sentinel  # ty: ignore[invalid-argument-type]


def test_a_second_network_under_a_registered_tag_is_refused(
    surrogate: dict[str, object],
) -> None:
    del surrogate

    class Other(SurrogateSolver):
        pass

    with pytest.raises(ValueError, match="Duplicate surrogate model 'persistence'"):
        register_surrogate_model(NETWORK_TAG)(Other)


def test_the_surrogate_block_leaves_no_trace_once_it_is_taken_away() -> None:
    with registered_plugin("surrogate"):
        assert NETWORK_TAG in SURROGATE_MODEL_CONFIGS.models

    assert NETWORK_TAG not in SURROGATE_MODEL_CONFIGS.models
    assert NETWORK_TAG not in SURROGATE_MODEL_REGISTRY
    with pytest.raises(ValueError, match="Unknown surrogate model 'persistence'"):
        get_surrogate_model_class(NETWORK_TAG)
    with pytest.raises(ValidationError):
        SurrogateSolverConfig.model_validate(
            {"model": {"type": NETWORK_TAG, "observables": ["density"]}}
        )
