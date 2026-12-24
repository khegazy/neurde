# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/context/build.py`: what `build_context` settles from a composed case.

The stored lattice frame a reload overrides, the velocity set the context does not hold,
and the physics dimension that a context holds. The rules for the dimension are tested
in `tests/context/test_dimension.py`.
"""

from __future__ import annotations

import pytest
from neurde.config.common.discretization import (
    DiscretizationConfig,
    resolve_discretization,
)
from neurde.config.common.lattice import LatticeConfig
from neurde.config.common.units import UnitsConfig
from neurde.config.tagged_unions import validate_physics_config
from neurde.context.build import lattice_context
from neurde.context.reload import Reload, stored_units_config
from neurde.lattice import get_velocity_set
from neurde.logging import NeurdeProcessLog
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
)
from tests.support.assertions import assert_close, narrow, present
from tests.support.cases import CASE_SOD_SUBSONIC, UNIT_VARIANTS, compose_case
from tests.support.contexts import (
    CPU64,
    case_context,
    grid_config,
)

STORED_SCALES = {"mass": 2.0, "length": 3.0, "time": 5.0, "temperature": 7.0}


# ------------------------------------------------------------------------------------ #
#                           What a reload overrides                                    #
# ------------------------------------------------------------------------------------ #


@pytest.mark.parametrize(
    "case",
    [
        pytest.param("testing/minimal", id="no-pin"),
        pytest.param("testing/minimal_compressible", id="equation-of-state-pin"),
    ],
)
def test_stored_scales_win(case: str) -> None:
    """
    A reload converts by the scales its file was written against, all four of them.

    The compressible physics pins the temperature scale to its equation of state on a
    fresh run. On a reload that pin must not replace the stored temperature scale: the
    file's temperatures were divided by the stored one.
    """
    reload = Reload(units=UnitsConfig(system="SI"), characteristic_scales=STORED_SCALES)
    reloaded = case_context(compose_case(case, UNIT_VARIANTS["SI"]), reload=reload)
    assert_close(reloaded.units.conversion.characteristic_scales, STORED_SCALES)


def test_a_fresh_compressible_run_pins_its_temperature_scale() -> None:
    """The precondition that makes the equation-of-state row of the test above mean
    something."""
    fresh = case_context(
        compose_case("testing/minimal_compressible", UNIT_VARIANTS["SI"])
    )
    assert fresh.units.conversion.characteristic_scales["temperature"] != 1.0


def test_a_reloaded_system_replaces_the_case_s() -> None:
    reload = Reload(units=UnitsConfig(system="CGS"), characteristic_scales=None)
    ctx = case_context(
        compose_case("testing/minimal", UNIT_VARIANTS["lattice"]), reload=reload
    )
    assert ctx.units.system.name == "CGS"


# ------------------------------------------------------------------------------------ #
#                        What the context does not hold                                #
# ------------------------------------------------------------------------------------ #


def test_the_context_holds_no_velocity_set() -> None:
    """The context reads the lattice class; the kinetic solver builds the set."""
    run_cfg = compose_case("testing/minimal", UNIT_VARIANTS["lattice"])
    ctx = case_context(run_cfg)
    assert not hasattr(ctx, "lattice")
    assert get_velocity_set(run_cfg.simulation.lattice).D == ctx.grid.D == 2


def test_an_unprocessed_optimal_case_is_refused() -> None:
    with pytest.raises(ValueError, match="optimize_grid"):
        resolve_discretization(
            DiscretizationConfig.model_validate(
                {"optimal": {"tau_target": 0.809}, "temporal": {"grid": 40}}
            )
        )


def test_an_impossible_dimension_is_refused_before_any_obstacle_is_built() -> None:
    """A bad configuration fails before anything costly is built: the case sets both
    ``obstacles`` and ``obstacles``, which building its obstacles refuses with another error."""
    run_cfg = compose_case(
        "flow_around_objects/cylinder",
        (
            *UNIT_VARIANTS["lattice"],
            "++physics.parameters.dimension=3",
            "++obstacles=[]",
        ),
    )
    with pytest.raises(ValueError, match="physics dimension 3"):
        case_context(run_cfg)


# ------------------------------------------------------------------------------------ #
#                     What a context built from a mesh holds                           #
# ------------------------------------------------------------------------------------ #


def test_a_context_built_from_a_mesh_refuses_a_dimension_above_the_grid_s() -> None:
    """The run-less builder states the same rule as the run's, in the same words."""
    physics = validate_physics_config(
        {
            "type": "weakly_compressible_isothermal_fluids",
            "parameters": {"reynolds": 100.0, "mach": 0.1, "dimension": 3},
        }
    )

    with pytest.raises(
        ValueError, match="physics dimension 3, the grid has dimension 2"
    ):
        lattice_context(
            physics,
            lattice_config=LatticeConfig(type="D2Q9"),
            discretization=grid_config((8, 8)),
            numeric=CPU64,
            logger=NeurdeProcessLog.null("tests.context"),
        )


def test_a_context_built_from_a_mesh_closes_a_reynolds_number_to_a_viscosity() -> None:
    """A compressible physics that states a Reynolds number and no viscosity builds,
    with the first length of the grid as the reference length, as in a run with no
    obstacle."""
    physics = validate_physics_config(
        {
            "type": "compressible_fluids",
            "parameters": {
                "specific_heat_ratio": 1.4,
                "reynolds": 100.0,
                "mach": 0.1,
                "prandtl": 0.71,
                "reference": {"density": 1.0, "temperature": 1.0},
            },
        }
    )

    context = lattice_context(
        physics,
        lattice_config=LatticeConfig(type="D2Q9"),
        discretization=grid_config((8, 8)),
        numeric=CPU64,
        logger=NeurdeProcessLog.null("tests.context"),
    )

    parameters = context.physics_parameters_as(
        CompressibleFluidsPhysicsParameters, reader="the test"
    )
    reference = parameters.reference
    assert_close(reference.length, 8.0)
    assert_close(
        present(parameters.dynamic_viscosity),
        present(reference.density)
        * present(reference.velocity)
        * 8.0
        / present(parameters.reynolds),
    )


def test_the_physics_dimension_converts_and_the_grid_lays_out() -> None:
    """
    `sod/subsonic` is 1-D physics on a 2-D strip.

    Its density converts per length (`kg/m`, `C_rho = m / L`), but its velocity is still
    laid out with the grid's two components on two spatial axes: the physics dimension
    never reaches a field's shape.
    """
    ctx = case_context(compose_case("sod/subsonic", UNIT_VARIANTS["SI_scaled"]))
    assert (ctx.grid.physical_dimension, ctx.grid.D) == (1, 2)
    scales = ctx.units.conversion.characteristic_scales
    assert_close(
        present(ctx.units["density"].factor), scales["mass"] / scales["length"]
    )
    assert ctx.units["density"].label == "kg/m"
    ctx.seal()
    velocity = ctx.variables.catalog.specs[("observables", "velocity")]
    assert velocity.components == 2


# The dict shape the reader reconstructs for a lattice dataset: system + fundamental
# strings + the per-variable unit-label table.
DATASET_LATTICE_UNITS = {
    "system": "lattice",
    "fundamental_units": {
        "length": "cell",
        "time": "step",
        "temperature": "T0",
        "mass": "m0",
        "pressure": "p0",
        "energy": "E0",
    },
    "unit_labels": {},
}


@pytest.mark.parametrize(
    "units",
    [
        stored_units_config(DATASET_LATTICE_UNITS),
        UnitsConfig.model_validate({"system": "lattice"}),
    ],
    ids=["dataset_units", "units_config_object"],
)
def test_a_compressible_context_builds_from_every_units_producer(
    units: UnitsConfig,
) -> None:
    """
    Training and evaluation hand the context the units block stored in a dataset,
    validated into a `UnitsConfig` at the attrs boundary; the simulate path hands it the
    case's own.

    A gamma-only compressible physics must keep the system name (a stored table never
    voids it) or its gas constant would resolve under no system and raise.
    """
    run_cfg = compose_case(CASE_SOD_SUBSONIC)
    run_cfg.simulation.units = units

    ctx = case_context(run_cfg)

    assert ctx.units.system.name == "lattice"
    assert float(
        narrow(ctx.physics_parameters, CompressibleFluidsPhysicsParameters).R_specific
    ) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "authored",
    [
        "physics.parameters.R_specific=2.0",
        "++physics.parameters.molar_mass=0.5",
    ],
)
def test_a_gas_constant_other_than_one_is_refused_under_the_lattice_system(
    authored: str,
) -> None:
    """The lattice gas constant is 1 by convention and nothing in that system converts the
    temperature a different one needs: the pressure a rollout returned came back short by
    that factor. A physical unit system takes it (its temperature scale absorbs it)."""
    run_cfg = compose_case(CASE_SOD_SUBSONIC, [authored])

    with pytest.raises(ValueError, match="gas constant of 2 under units: lattice"):
        case_context(run_cfg)


@pytest.mark.parametrize("system", ["lattice", "none"])
@pytest.mark.parametrize(
    "scales",
    [
        {"length": 2.0},
        {"time": 5.0},
        {"density": 2.0},
        {"temperature": 3.0},
    ],
    ids=lambda scales: next(iter(scales)),
)
def test_a_stated_scale_is_refused_under_lattice_and_none(
    system: str, scales: dict[str, float]
) -> None:
    """
    A stated scale is refused, with the unit systems that read it.

    The case's numbers are the solver's under ``lattice`` and ``none``, so a stated scale
    used to be dropped without a word, the finite-volume run's too.
    """
    run_cfg = compose_case(CASE_SOD_SUBSONIC)
    run_cfg.simulation.units = UnitsConfig(system=system, characteristic_scales=scales)

    with pytest.raises(
        ValueError, match=rf"units: {system} converts by no scale"
    ) as caught:
        case_context(run_cfg)

    assert next(iter(scales)) in str(caught.value)
    assert "SI, CGS or custom" in str(caught.value)


@pytest.mark.parametrize("system", ["lattice", "none"])
def test_a_scale_of_one_is_the_identity_and_stands_under_the_lattice_systems(
    system: str,
) -> None:
    run_cfg = compose_case(CASE_SOD_SUBSONIC)
    run_cfg.simulation.units = UnitsConfig(
        system=system,
        characteristic_scales={
            "length": 1.0,
            "time": 1.0,
            "density": 1.0,
            "temperature": 1.0,
        },
    )

    ctx = case_context(run_cfg)

    assert_close(
        ctx.units.conversion.characteristic_scales,
        {"mass": 1.0, "length": 1.0, "time": 1.0, "temperature": 1.0},
    )
