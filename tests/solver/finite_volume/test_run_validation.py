# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Finite-volume run validation and numerical defaults (`neurde/solver/finite_volume/run_validation.py`).

A finite-volume run is adaptive, compressible, on a provided mesh with a transport
closure; the checks say which of those a composed case broke.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from neurde.config.common.boundary_conditions import BoundaryConditions
from neurde.config.physics.compressible_fluids import CompressibleFluidsParameters
from neurde.config.run_models import NeurdeRunConfig
from neurde.solver.finite_volume.physics.compressible_fluids import (
    FiniteVolumeCompressibleFluids,
)
from neurde.solver.finite_volume.physics.weakly_compressible_isothermal_fluids import (
    FiniteVolumeWeaklyCompressibleIsothermalFluids,
)
from neurde.solver.finite_volume.run_validation import (
    finite_volume_physics_class,
    validate_finite_volume_run,
)
from tests.support.assertions import present
from tests.support.cases import compose_case, with_case_update

Break = Callable[[NeurdeRunConfig], dict[str, object]]
"""The ``case`` fields a refusal row replaces, read off the composed run."""


def _parameters(**changes: object) -> Break:
    def replace_parameters(run_cfg: NeurdeRunConfig) -> dict[str, object]:
        parameters = present(run_cfg.case.physics.parameters).model_copy(update=changes)
        return {
            "physics": run_cfg.case.physics.model_copy(
                update={"parameters": parameters}
            )
        }

    return replace_parameters


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param(
            lambda run_cfg: {
                "discretization": run_cfg.case.discretization.model_copy(
                    update={
                        "spatial": run_cfg.case.discretization.spatial.model_copy(
                            update={"grid": None}
                        )
                    }
                )
            },
            "spatial requires grid and length",
            id="spatial_without_a_grid",
        ),
        pytest.param(
            lambda run_cfg: {
                "physics": run_cfg.case.physics.model_copy(update={"type": "acoustic"})
            },
            "compressible_fluids",
            id="physics_other_than_compressible_fluids",
        ),
        pytest.param(
            _parameters(dynamic_viscosity=None, mach=None, reynolds=None),
            "viscosity",
            id="no_viscosity_closure",
        ),
        pytest.param(_parameters(prandtl=None), "prandtl", id="no_prandtl_number"),
        pytest.param(
            _parameters(prandtl=1.5), "prandtl <= 1", id="prandtl_number_above_one"
        ),
        pytest.param(
            lambda run_cfg: {
                "lattice": run_cfg.case.lattice.model_copy(
                    update={"shifts": [0.5, 0.0]}
                )
            },
            "zero lattice.shifts",
            id="non_zero_lattice_shifts",
        ),
    ],
)
def test_a_finite_volume_run_that_breaks_a_requirement_is_refused(
    change: Break, message: str
) -> None:
    run_cfg = compose_case("sod/default")
    with pytest.raises(ValueError, match=message):
        validate_finite_volume_run(with_case_update(run_cfg, **change(run_cfg)))


def test_a_freestream_reynolds_hold_supplies_the_viscosity() -> None:
    run_cfg = compose_case("ibm/cylinder_finite_volume")
    parameters = run_cfg.case.physics.parameters
    assert isinstance(parameters, CompressibleFluidsParameters)
    assert parameters.dynamic_viscosity is None
    assert parameters.mach is not None
    assert parameters.reynolds is not None

    validate_finite_volume_run(run_cfg)


def test_a_decomposed_finite_volume_run_is_refused_for_want_of_a_halo_exchange() -> (
    None
):
    """The step is single-rank: a slice per rank with no exchange would be silently
    wrong, so the run is refused rather than set up."""
    with pytest.raises(ValueError, match="no halo exchange"):
        compose_case("sod/default", ["domain_decomposition.enabled=true"])


def test_the_physics_a_finite_volume_run_may_name_are_the_ones_that_declare_its_populations() -> (
    None
):
    """The allow-list is the physics' own declaration: a physics without a ``finite_volume``
    population model is refused by what it lacks, and the message lists those that have
    one."""
    run_cfg = compose_case("sod/default")
    acoustic = with_case_update(
        run_cfg, physics=run_cfg.case.physics.model_copy(update={"type": "acoustic"})
    )

    with pytest.raises(
        ValueError,
        match=r"\['compressible_fluids', 'compressible_mhd', 'shallow_water', "
        r"'weakly_compressible_isothermal_fluids'\].*'finite_volume' populations",
    ):
        finite_volume_physics_class(acoustic)

    assert finite_volume_physics_class(run_cfg) is FiniteVolumeCompressibleFluids
    weakly = compose_case("testing/finite_volume_weakly_compressible_2d")
    assert (
        finite_volume_physics_class(weakly)
        is FiniteVolumeWeaklyCompressibleIsothermalFluids
    )


def test_a_physics_with_no_requirement_of_its_own_is_not_asked_for_one() -> None:
    run_cfg = compose_case("testing/finite_volume_weakly_compressible_2d")

    assert FiniteVolumeWeaklyCompressibleIsothermalFluids.validate_run(run_cfg) is None


def test_a_finite_volume_solver_refuses_an_initial_population_corrector() -> None:
    """
    The correction is written for the lattice population.

    The finite-volume step's transformed populations were never checked against it.
    """
    from neurde.simulation.access import kinetic_solver_of
    from tests.support.finite_volume_solver import finite_volume_solver
    from tests.support.solvers import fresh_solver_for

    solver = finite_volume_solver(kinetic_solver_of(fresh_solver_for("sod/default")))
    with pytest.raises(ValueError, match="cannot take an initial population corrector"):
        solver.seed_populations_from_observables(
            solver.make_fields(observables={}, units="lattice"),
            population_corrector=lambda *args: {},
        )


@pytest.mark.parametrize(
    "collision", ("mrt", "regularized", "recursive_regularized", "kbc", "entropic_bgk")
)
def test_a_finite_volume_run_is_refused_a_collision_other_than_bgk(
    collision: str,
) -> None:
    """The lattice step reads ``case.collision``; the finite-volume step relaxes by BGK
    and used to run a case that stated another as if it had not."""
    stabilizer = (
        ["+collision/stabilizer@case.collision.stabilizer=kbc"]
        if collision == "kbc"
        else []
    )
    with pytest.raises(ValueError, match="relaxes by BGK only"):
        compose_case(
            "sod/default", [f"+collision@case.collision={collision}", *stabilizer]
        )


POROUS = "++case.porous_medium={value: 0.5}"


def test_a_finite_volume_run_may_state_a_porous_medium() -> None:
    run_cfg = compose_case("testing/finite_volume_weakly_compressible_2d", [POROUS])

    assert validate_finite_volume_run(run_cfg) is None


def test_a_finite_volume_run_may_state_a_porous_medium_between_open_faces() -> None:
    run_cfg = compose_case(
        "testing/finite_volume_weakly_compressible_2d",
        [
            POROUS,
            "~case.boundary_conditions",
            "++case.boundary_conditions={x: {low: {type: fixed_state, "
            "state: [1.0, 0.0, 0.0, 0.0]}, high: {type: neuman}}, "
            "Periodic: {axes: [y]}}",
        ],
    )

    assert validate_finite_volume_run(run_cfg) is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            [POROUS, "++case.subgrid.effective={type: tau_net}"],
            "learned closure",
        ),
    ],
    ids=("learned_effective_viscosity",),
)
def test_a_finite_volume_run_is_refused_a_medium_it_cannot_carry(
    overrides: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        compose_case("testing/finite_volume_weakly_compressible_2d", overrides)


def test_a_finite_volume_run_is_refused_a_medium_its_physics_has_no_porous_variant_for() -> (
    None
):
    with pytest.raises(ValueError, match="has no porous variant"):
        compose_case("testing/minimal_compressible_mhd_finite_volume", [POROUS])


def test_a_finite_volume_run_may_state_bgk() -> None:
    run_cfg = compose_case("sod/default", ["+collision@case.collision=bgk"])

    assert validate_finite_volume_run(run_cfg) is None


def test_a_finite_volume_run_is_refused_a_closure_that_needs_the_lattice_populations() -> (
    None
):
    with pytest.raises(ValueError, match="not a closure of the velocity gradient"):
        compose_case("sod/default", ["+subgrid/eddy@case.subgrid.eddy=smagorinsky"])


def test_a_finite_volume_run_is_refused_an_eddy_closure_that_is_not_registered() -> (
    None
):
    with pytest.raises(ValueError, match="no_such_closure.*'wale'"):
        compose_case(
            "sod/default",
            ["+case.subgrid.eddy={type: no_such_closure, constant: 0.1}"],
        )


def test_a_finite_volume_run_is_refused_a_stabilizer_model() -> None:
    """A stabilizer corrects the lattice step's time from its populations: only a
    deployed model can state one on a finite-volume case, which has no collision to
    state a stabilizer on."""
    with pytest.raises(ValueError, match="stabilizer"):
        compose_case("sod/default", ["model=stabilizer_mlp"], task="eval_solver")


@pytest.mark.parametrize("closure", ("wale", "vreman", "dynamic_gradient_smagorinsky"))
def test_a_finite_volume_run_may_state_a_gradient_closure_on_a_periodic_isothermal_fluid(
    closure: str,
) -> None:
    run_cfg = compose_case(
        "testing/finite_volume_weakly_compressible_2d",
        [f"+subgrid/eddy@case.subgrid.eddy={closure}"],
    )

    assert validate_finite_volume_run(run_cfg) is None


def test_a_finite_volume_run_is_refused_a_gradient_closure_on_a_gas() -> None:
    """
    The closure raises the time of one isothermal population.

    The time is that of [@Malaspinas2012, Sec. 5.2]. A gas has two, with a heat flux.
    """
    with pytest.raises(ValueError, match="single isothermal population"):
        compose_case("sod/default", ["+subgrid/eddy@case.subgrid.eddy=wale"])


def test_a_finite_volume_run_is_refused_a_gradient_closure_between_open_faces() -> None:
    with pytest.raises(ValueError, match="takes a periodic domain"):
        compose_case(
            "testing/finite_volume_weakly_compressible_2d",
            [
                "+subgrid/eddy@case.subgrid.eddy=wale",
                "~case.boundary_conditions",
                "++case.boundary_conditions={x: {low: {type: fixed_state, "
                "state: [1.0, 0.0, 0.0, 0.0]}, high: {type: neuman}}, "
                "Periodic: {axes: [y]}}",
            ],
        )


@pytest.mark.parametrize("sensor", ("pressure_sensor", "ducros_sensor"))
def test_a_finite_volume_run_may_state_a_shock_viscosity_on_a_gas(sensor: str) -> None:
    run_cfg = compose_case(
        "sod/default", [f"+subgrid/shock@case.subgrid.shock={sensor}"]
    )

    assert validate_finite_volume_run(run_cfg) is None


@pytest.mark.parametrize("sensor", ("pressure_sensor", "ducros_sensor"))
def test_a_finite_volume_run_may_not_state_a_shock_viscosity_on_an_isothermal_fluid(
    sensor: str,
) -> None:
    """The recorded pressure of the fluid is a fluctuation about zero, and a sensor takes
    ratios of the pressure of a gas."""
    with pytest.raises(ValueError, match="pressure of a gas"):
        validate_finite_volume_run(
            compose_case(
                "testing/finite_volume_weakly_compressible_2d",
                [f"+subgrid/shock@case.subgrid.shock={sensor}"],
            )
        )


def test_a_finite_volume_case_that_replaces_a_populations_closure_is_refused_at_validation() -> (
    None
):
    with pytest.raises(ValueError, match="relaxes toward.*'grad'"):
        compose_case("sod/default", ["++case.equilibrium_closure.ft.type=polynomial"])


def test_the_roe_seed_is_refused_for_a_model_with_no_gas_energy() -> None:
    """The Roe average is of an ideal gas's enthalpy: the gas takes it, and the
    isothermal fluid is told so at validation rather than at its first face."""
    overrides = ["++case.solver.transport.face_pc.seed=roe"]

    validate_finite_volume_run(compose_case("sod/default", overrides))
    with pytest.raises(ValueError, match="'roe' face predictor seed"):
        validate_finite_volume_run(
            compose_case("testing/finite_volume_weakly_compressible_2d", overrides)
        )


def test_a_face_that_states_a_pressure_is_refused_for_a_physics_that_cannot_close_it() -> (
    None
):
    """A fixed state, an inlet, a strip or a shock front names a mass and a pressure;
    the gas and the isothermal fluid close them into a frame state, and compressible MHD
    (whose state also has a magnetic field) does not."""
    stated = BoundaryConditions.model_validate(
        {
            "x": {
                "low": {"type": "fixed_state", "state": [1.0, 0.0, 0.0, 1.0]},
                "high": {"type": "outflow"},
            },
            "y": {"low": {"type": "reflective"}, "high": {"type": "outflow"}},
        }
    )
    plain = BoundaryConditions.model_validate(
        {
            "x": {"low": {"type": "reflective"}, "high": {"type": "outflow"}},
            "y": {"low": {"type": "outflow"}, "high": {"type": "reflective"}},
        }
    )
    assert stated.states_pressure(2) and not plain.states_pressure(2)
    mhd = compose_case("testing/minimal_compressible_mhd_finite_volume")

    with pytest.raises(ValueError, match="cannot close into a frame state"):
        validate_finite_volume_run(with_case_update(mhd, boundary_conditions=stated))
    validate_finite_volume_run(
        with_case_update(compose_case("sod/default"), boundary_conditions=stated)
    )
