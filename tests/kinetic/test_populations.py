# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The populations a physics advects (`neurde/kinetic/populations.py`).

A physics declares one population model per solver family that steps it
(`LBMPopulationModel`, `FiniteVolumePopulationModel`): the populations (their labels, equilibria,
component counts, and for the finite-volume solver their Grad contracts) and the conserved fields as sums over
them. An equilibrium is not declared: its key is the label and `eq`. The model refuses a declaration that names a population twice, sums one it does not
advect, or leaves one with no dimension, or names a mass population it does not advect, or
makes a signed one its mass or energy; the registered physics' models are read by the solvers
that build them.
"""

from __future__ import annotations

import pytest
from neurde.config.components.closure import (
    EntropicClosure,
    ExtendedClosure,
    GradClosure,
    LevermoreClosure,
    LevermoreIsothermalClosure,
    MhdFClosure,
    MhdGClosure,
    PolynomialClosure,
)
from neurde.config.components.learned_closure import LearnedClosure
from neurde.kinetic.contracts import GradPopulationContract
from neurde.kinetic.moments import Moment, Term, summed_moments
from neurde.kinetic.populations import (
    FiniteVolumePopulation,
    FiniteVolumePopulationModel,
    LBMPopulation,
    LBMPopulationModel,
    Relaxes,
    SolverFamily,
)
from neurde.physics_schemes.registry import PHYSICS_REGISTRY, get_populations
from neurde.simulation.access import kinetic_solver_of
from tests.support.assertions import narrow
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import fresh_solver_for, solver_for

MASS = Moment("density", Term("F", 0))
F = LBMPopulation("F")
GMAG = LBMPopulation("Gmag", vector=True, signed=True)


def test_a_model_names_its_labels_and_equilibria() -> None:
    model = LBMPopulationModel(
        (F, GMAG),
        (MASS, Moment("field", Term("Gmag", 0, node_axis=2))),
        mass_label="F",
    )

    assert model.labels == ("F", "Gmag")
    assert model.equilibria == ("Feq", "Gmageq")
    assert model.vector_components(2) == {"Gmag": 2}
    assert model.vector_components(3) == {"Gmag": 3}
    assert model.named("Feq") is F
    assert model.named("F") is F


def test_only_a_vector_population_has_components() -> None:
    signed_scalar = LBMPopulation("psi", signed=True)

    assert (GMAG.components_in(2), GMAG.components_in(3)) == (2, 3)
    assert (F.components_in(2), signed_scalar.components_in(2)) == (0, 0)
    model = LBMPopulationModel(
        (F, GMAG, signed_scalar),
        (
            MASS,
            Moment("field", Term("Gmag", 0, node_axis=2)),
            Moment("psi", Term("psi", 0)),
        ),
        mass_label="F",
    )
    assert model.vector_components(2) == {"Gmag": 2}


def test_an_equilibrium_key_is_the_label_and_eq_without_the_tilde_of_a_finite_volume_label() -> (
    None
):
    """Nothing declares an equilibrium: the lattice ``F`` relaxes toward ``Feq``, and
    the finite-volume ``ft``, whose label ends in the tilde of the transformed population,
    toward ``feq``."""
    finite_volume = FiniteVolumePopulation(
        "ft",
        grad_contract=GradPopulationContract.F,
        equilibrium_closure=GradClosure(type="grad"),
    )

    assert (F.equilibrium, GMAG.equilibrium, finite_volume.equilibrium) == (
        "Feq",
        "Gmageq",
        "feq",
    )
    with pytest.raises(ValueError, match="ends in the tilde"):
        FiniteVolumePopulation(
            "f",
            grad_contract=GradPopulationContract.F,
            equilibrium_closure=GradClosure(type="grad"),
        )


def test_a_name_the_model_does_not_advect_is_refused() -> None:
    model = LBMPopulationModel((F,), (MASS,), mass_label="F")

    with pytest.raises(KeyError, match="no population 'G'"):
        model.named("G")


@pytest.mark.parametrize(
    ("populations", "moments", "message"),
    [
        pytest.param((F, F), (MASS,), "repeat", id="a-label-twice"),
        pytest.param(
            (F, LBMPopulation("Feq")),
            (MASS, Moment("energy", Term("Feq", 0))),
            "repeat",
            id="an-equilibrium-that-is-another-label",
        ),
        pytest.param(
            (F,),
            (Moment("density", Term("H", 0)),),
            "does not advect",
            id="a-sum-over-a-population-it-lacks",
        ),
        pytest.param(
            (F, LBMPopulation("G", vector=True, signed=True)),
            (MASS,),
            "no quantity",
            id="a-population-with-no-dimension",
        ),
    ],
)
def test_a_model_that_contradicts_itself_is_refused(
    populations: tuple[LBMPopulation, ...], moments: tuple[Moment, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        LBMPopulationModel(populations, moments, mass_label="F")


@pytest.mark.parametrize("name", sorted(PHYSICS_REGISTRY))
def test_every_physics_declares_the_populations_the_lbm_advects(name: str) -> None:
    model = get_populations(name, "lbm")

    assert model.labels
    assert set(summed_moments(model.moments)) == set(model.labels)


@pytest.mark.parametrize(
    ("physics", "solver_family", "mass", "energy"),
    [
        pytest.param("compressible_fluids", "lbm", "F", "G", id="compressible-lbm"),
        pytest.param(
            "compressible_fluids",
            "finite_volume",
            "ft",
            "gt",
            id="compressible-finite_volume",
        ),
        pytest.param(
            "weakly_compressible_isothermal_fluids", "lbm", "F", None, id="wc"
        ),
        pytest.param("acoustic", "lbm", "F", None, id="acoustic"),
        pytest.param("shallow_water", "lbm", "F", None, id="shallow-water"),
        pytest.param("mhd", "lbm", "F", None, id="mhd-has-a-field-not-an-energy"),
    ],
)
def test_a_model_says_which_population_is_its_mass_and_which_its_energy(
    physics: str, solver_family: SolverFamily, mass: str, energy: str | None
) -> None:
    model = get_populations(physics, solver_family)

    assert model.mass_label == mass
    assert model.energy_label == energy
    assert model.has_energy == (energy is not None)


def test_the_mass_is_declared_and_the_energy_is_the_one_the_moment_sums() -> None:
    """Nothing says a mass population is ``F``, an energy one ``G`` or the mass
    first."""
    model = LBMPopulationModel(
        (LBMPopulation("e"), LBMPopulation("h")),
        (
            Moment("height", Term("h", 0)),
            Moment("momentum_density", Term("h", 1)),
            Moment("energy_density", Term("h", 2, 0.5), Term("e", 0)),
        ),
        mass_label="h",
    )

    assert (model.mass_label, model.energy_label) == ("h", "e")
    assert model.mass_observable == "height"


def test_an_energy_summed_from_the_mass_population_alone_has_no_energy_population() -> (
    None
):
    model = LBMPopulationModel(
        (F,), (MASS, Moment("energy_density", Term("F", 2, 0.5))), mass_label="F"
    )

    assert model.has_energy
    assert model.energy_label is None


def test_a_vector_population_is_signed() -> None:
    with pytest.raises(ValueError, match="declare it signed"):
        LBMPopulation("Gmag", vector=True)


@pytest.mark.parametrize(
    ("populations", "moments", "mass", "message"),
    [
        pytest.param(
            (F,), (MASS,), "H", "mass population 'H' is not one", id="a-mass-it-lacks"
        ),
        pytest.param(
            (LBMPopulation("F", signed=True),),
            (MASS,),
            "F",
            "mass or the energy of the model",
            id="a-signed-mass",
        ),
        pytest.param(
            (F, LBMPopulation("G", signed=True)),
            (MASS, Moment("energy_density", Term("G", 0))),
            "F",
            "mass or the energy of the model",
            id="a-signed-energy",
        ),
    ],
)
def test_a_mass_or_energy_population_the_model_cannot_have_is_refused(
    populations: tuple[LBMPopulation, ...],
    moments: tuple[Moment, ...],
    mass: str,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        LBMPopulationModel(populations, moments, mass_label=mass)


@pytest.mark.parametrize(
    ("relaxes", "labels"),
    [
        ("all", ("F", "G", "Gmag")),
        ("unsigned", ("F", "G")),
        ("mass", ("F",)),
    ],
)
def test_a_collision_relaxes_the_populations_its_kind_names(
    relaxes: Relaxes, labels: tuple[str, ...]
) -> None:
    model = LBMPopulationModel(
        (F, LBMPopulation("G"), GMAG),
        (
            MASS,
            Moment("energy_density", Term("G", 0)),
            Moment("field", Term("Gmag", 0, node_axis=2)),
        ),
        mass_label="F",
    )

    assert model.relaxed_by(relaxes) == labels


def test_an_energy_that_is_no_gas_has_none_of_the_gas_s_split() -> None:
    """The nontranslational split (a temperature recovered from the energy population,
    its heat flux and its capacity) is a gas's: a conserved scalar that is energy and
    nothing more declares it is not."""
    closure = GradClosure(type="grad")
    f = FiniteVolumePopulation(
        "ft", grad_contract=GradPopulationContract.F, equilibrium_closure=closure
    )
    g = FiniteVolumePopulation(
        "gt", grad_contract=GradPopulationContract.G, equilibrium_closure=closure
    )
    mass = Moment("density", Term("ft", 0))
    moments = (mass, Moment("energy_density", Term("gt", 0)))

    gas = FiniteVolumePopulationModel((f, g), moments, mass_label="ft")
    scalar = FiniteVolumePopulationModel(
        (f, g), moments, mass_label="ft", gas_energy=False
    )

    assert gas.has_energy and gas.has_gas_energy
    assert scalar.has_energy and not scalar.has_gas_energy
    assert not FiniteVolumePopulationModel(
        (f,), (mass,), mass_label="ft"
    ).has_gas_energy


@pytest.mark.parametrize("solver_family", ["lbm", "finite_volume"])
def test_a_quantity_is_carried_by_the_population_whose_zeroth_moment_it_is(
    solver_family: SolverFamily,
) -> None:
    """A vector (the momentum, the field) is one population holding every component, on
    either solver."""
    model = get_populations("compressible_mhd", solver_family)
    labels = model.labels

    assert model.carrier("density") == labels[0]
    assert model.carrier("momentum_density") == labels[1]
    assert model.carrier("energy_density") == labels[2]
    assert model.carrier("magnetic_field") == labels[3]
    with pytest.raises(
        KeyError, match="no population is the zeroth moment of 'pressure'"
    ):
        model.carrier("pressure")


@pytest.mark.parametrize("D", [1, 2, 3])
def test_a_field_has_one_component_per_axis_and_nothing_else_has_any(D: int) -> None:
    assert GMAG.components_in(D) == D
    assert F.components_in(D) == 0


def test_a_physics_without_a_model_for_a_kind_cannot_be_stepped_in_it() -> None:
    with pytest.raises(ValueError, match="declares no 'finite_volume' populations"):
        get_populations("acoustic", "finite_volume")


def test_the_compressible_physics_names_one_pair_per_solver() -> None:
    lbm = get_populations("compressible_fluids", "lbm")
    finite_volume = get_populations("compressible_fluids", "finite_volume")

    assert (lbm.labels, lbm.equilibria) == (("F", "G"), ("Feq", "Geq"))
    assert (finite_volume.labels, finite_volume.equilibria) == (
        ("ft", "gt"),
        ("feq", "geq"),
    )
    assert finite_volume.contracts == frozenset({"f", "g"})
    # The sums differ: the LBM's G carries twice the energy; the finite-volume energy is the
    # kinetic energy of ft plus the internal energy of gt.
    assert [m.terms for m in lbm.moments if m.name == "energy_density"] != [
        m.terms for m in finite_volume.moments if m.name == "energy_density"
    ]


def test_an_solver_advects_the_populations_of_its_kind() -> None:
    finite_volume = finite_volume_solver(
        solver_for("sod/default", "case.discretization.spatial.grid=[16]")
    )
    lbm = kinetic_solver_of(fresh_solver_for("testing/minimal_compressible"))

    assert finite_volume.dist_labels == ("ft", "gt")
    assert finite_volume.physics is not None
    assert finite_volume.physics.populations is finite_volume.physics.populations
    assert lbm.dist_labels == ("F", "G")


def test_the_kinetics_model_only_the_finite_volume_populations() -> None:
    """Built once by the solver that advects them, with each population's closure as its
    equilibrium."""
    finite_volume = finite_volume_solver(
        solver_for("sod/default", "case.discretization.spatial.grid=[16]")
    )

    assert finite_volume.kinetics.equilibria is finite_volume.equilibria
    assert set(finite_volume.equilibria) == {"ft", "gt"}
    assert (
        finite_volume.kinetics.lattice_for(GradPopulationContract.F)
        is finite_volume.lattice
    )


def test_the_finite_volume_model_names_the_equilibrium_each_population_relaxes_toward() -> (
    None
):
    """The LBM takes its closures from the run's configuration, so its populations name
    none; the finite-volume model names a closed-form one per population, each writing the key
    the population declares."""
    finite_volume = get_populations("compressible_fluids", "finite_volume")

    assert [
        (
            p.equilibrium_closure.type,
            narrow(p.equilibrium_closure, GradClosure).role,
        )
        for p in finite_volume.populations
    ] == [
        ("grad", "mass"),
        ("grad", "energy"),
    ]
    solver = finite_volume_solver(
        solver_for("sod/default", "case.discretization.spatial.grid=[16]")
    )
    assert {
        label: component.equilibrium_key
        for label, component in solver.equilibria.items()
    } == {"ft": "feq", "gt": "geq"}


def test_a_case_may_set_the_options_of_a_populations_closure_but_not_replace_it() -> (
    None
):
    """``equilibrium_closure`` is laid over the model's own equilibrium closures, by
    population label; a closure of another family, an energy closure on the mass
    population, or a label the model has no population for is refused rather than
    silently ignored."""
    model = get_populations("compressible_fluids", "finite_volume")
    own = {p.label: p.equilibrium_closure for p in model.populations}

    assert model.equilibrium_closures_under(None) == own
    tuned = GradClosure(type="grad", input_observables=["density"])
    assert model.equilibrium_closures_under({"ft": tuned}) == {**own, "ft": tuned}

    with pytest.raises(ValueError, match="'polynomial' closure.*not replace"):
        model.equilibrium_closures_under({"ft": PolynomialClosure(type="polynomial")})
    with pytest.raises(ValueError, match="'grad' closure.*not replace"):
        model.equilibrium_closures_under(
            {"ft": GradClosure(type="grad", role="energy")}
        )
    with pytest.raises(ValueError, match="not one of this model's populations"):
        model.equilibrium_closures_under({"F": PolynomialClosure(type="polynomial")})


def test_the_solver_builds_the_closure_the_case_states() -> None:
    """The case's ``equilibrium_closure`` reaches the component built for the
    population."""
    stated = ["density", "temperature"]
    solver = finite_volume_solver(
        solver_for(
            "sod/default",
            "case.discretization.spatial.grid=[16]",
            "++case.equilibrium_closure.ft.type=grad",
            f"++case.equilibrium_closure.ft.input_observables={stated}".replace(
                " ", ""
            ),
        )
    )

    assert solver.equilibria["ft"].model_config.input_observables == stated
    assert solver.equilibria["gt"].model_config.input_observables is None


MHD = get_populations("mhd", "lbm")
MHD_F = MhdFClosure(type="mhd_f")
MHD_G = MhdGClosure(type="mhd_g")


@pytest.mark.parametrize(
    ("label", "closure"),
    [
        pytest.param("F", PolynomialClosure(type="polynomial"), id="hydrodynamic-on-F"),
        pytest.param("Gmag", PolynomialClosure(type="polynomial"), id="scalar-on-Gmag"),
        pytest.param("Gmag", MHD_F, id="the-F-closure-on-Gmag"),
        pytest.param("F", MHD_G, id="the-Gmag-closure-on-F"),
    ],
)
def test_a_numeric_closure_the_population_does_not_name_is_refused(
    label: str, closure: PolynomialClosure | MhdFClosure | MhdGClosure
) -> None:
    """MHD's ``F`` equilibrium has the magnetic stress in its second moment: a closure
    that does not carry it steps and drops the Lorentz force."""
    with pytest.raises(
        ValueError, match=f"not a numeric closure for population '{label}'"
    ):
        MHD.refuse_foreign_equilibrium_closures({label: closure})


def test_the_closures_a_population_names_and_a_learned_one_are_accepted() -> None:
    learned = LearnedClosure.model_construct(type="learned_equilibrium")

    assert MHD.refuse_foreign_equilibrium_closures({"F": MHD_F, "Gmag": MHD_G}) is None
    assert (
        MHD.refuse_foreign_equilibrium_closures({"F": learned, "Gmag": learned}) is None
    )


def test_a_population_that_names_no_closures_takes_any() -> None:
    physics = get_populations("weakly_compressible_isothermal_fluids", "lbm")
    assert physics.named("F").numeric_closures is None
    assert (
        physics.refuse_foreign_equilibrium_closures(
            {"F": PolynomialClosure(type="polynomial")}
        )
        is None
    )


COMPRESSIBLE = get_populations("compressible_fluids", "lbm")


@pytest.mark.parametrize(
    ("label", "closure"),
    [
        pytest.param("F", ExtendedClosure(type="extended"), id="F-product-form"),
        pytest.param("G", ExtendedClosure(type="extended"), id="G-product-form"),
        pytest.param("G", LevermoreClosure(type="levermore"), id="G-levermore"),
    ],
)
def test_the_compressible_populations_take_the_closures_that_carry_their_moments(
    label: str, closure: ExtendedClosure | LevermoreClosure
) -> None:
    assert COMPRESSIBLE.refuse_foreign_equilibrium_closures({label: closure}) is None


@pytest.mark.parametrize(
    ("label", "closure"),
    [
        pytest.param("F", EntropicClosure(type="entropic"), id="F-entropic"),
        pytest.param("F", PolynomialClosure(type="polynomial"), id="F-polynomial"),
        pytest.param(
            "F",
            LevermoreIsothermalClosure(type="levermore_isothermal"),
            id="F-isothermal-maxent",
        ),
        pytest.param("F", LevermoreClosure(type="levermore"), id="F-energy-maxent"),
        pytest.param("G", EntropicClosure(type="entropic"), id="G-entropic"),
        pytest.param("G", PolynomialClosure(type="polynomial"), id="G-polynomial"),
        pytest.param(
            "G",
            LevermoreIsothermalClosure(type="levermore_isothermal"),
            id="G-isothermal-maxent",
        ),
    ],
)
def test_a_closure_that_does_not_carry_the_compressible_moments_is_refused(
    label: str,
    closure: EntropicClosure
    | PolynomialClosure
    | LevermoreIsothermalClosure
    | LevermoreClosure,
) -> None:
    """``F`` has the gas's pressure tensor at its own temperature and ``G`` the gas's
    energy: an isothermal closure carries the lattice's temperature (``entropic`` is derived
    at it and conserves nothing off it) and a mass closure seeds ``G`` with ``sum G = rho``,
    and they roll out all the same."""
    with pytest.raises(
        ValueError, match=f"not a numeric closure for population '{label}'"
    ):
        COMPRESSIBLE.refuse_foreign_equilibrium_closures({label: closure})
