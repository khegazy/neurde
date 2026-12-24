# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The reference equilibrium of a synthetic dataset: `neurde/data/synthetic/reference_equilibrium.py`.

The numeric closure behind the targets and the equilibrium each sample is paired with.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.components.closure import LevermoreClosure, PolynomialClosure
from neurde.data.synthetic.reference_equilibrium import (
    resolve_reference_equilibrium_config,
    validate_dataset_input_observables,
)
from neurde.equilibrium_closures.numeric.polynomial import (
    compute_isothermal_polynomial_equilibrium,
)
from neurde.lattice import get_lattice
from neurde.logging import NeurdeProcessLog
from tests.support.assertions import narrow, present
from tests.support.cases import (
    compose_case,
    compose_synthetic,
    compose_synthetic_learned_closure,
    learned_closure,
)
from tests.support.contexts import CPU64
from tests.support.datasets import synthetic_dataset

RUN = compose_synthetic_learned_closure()
LEARNED = learned_closure(RUN, "F")
FIXED_NUMERIC = present(RUN.simulation.equilibrium_closure)["F"]
POLYNOMIAL = compose_synthetic(
    "testing/minimal",
    "acoustic_macroscopic",
    "++equilibrium_closure.F=polynomial",
)
LEVERMORE_G = compose_synthetic(
    "testing/minimal_compressible",
    "compressible_macroscopic",
    "task.train.dataset.target_dists=[Geq]",
    population="G",
)


def test_the_reference_of_a_learned_closure_is_the_numeric_closure_it_names() -> None:
    resolved = resolve_reference_equilibrium_config(LEARNED)

    assert resolved.type == present(LEARNED.reference_equilibrium).type == "mhd_f"
    assert resolved.input_observables == LEARNED.input_observables


def test_a_fixed_numeric_closure_has_nothing_to_pretrain() -> None:
    with pytest.raises(ValueError, match="fixed numeric closure"):
        resolve_reference_equilibrium_config(FIXED_NUMERIC)


def test_a_learned_closure_must_name_its_reference() -> None:
    without_reference = LEARNED.model_copy(update={"reference_equilibrium": None})

    with pytest.raises(ValueError, match="reference_equilibrium"):
        resolve_reference_equilibrium_config(without_reference)


def test_the_dataset_must_read_exactly_the_observables_the_closure_takes() -> None:
    with pytest.raises(ValueError, match="must exactly match"):
        validate_dataset_input_observables(["density", "velocity"], LEARNED)


@pytest.mark.parametrize(
    "observables",
    ["all", ["density", "velocity", "magnetic_field"]],
    ids=["all-shorthand", "exact-list"],
)
def test_the_dataset_may_say_all_or_list_the_closures_observables(
    observables: str | list[str],
) -> None:
    assert validate_dataset_input_observables(observables, LEARNED) is None


def test_the_polynomial_target_is_the_polynomial_equilibrium_of_the_sampled_state() -> (
    None
):
    sample = synthetic_dataset(POLYNOMIAL)[5]
    lattice = get_lattice(
        POLYNOMIAL.simulation.lattice,
        CPU64,
        logger=NeurdeProcessLog.null("neurde.tests"),
    )
    density = sample.input.observables["density"].unsqueeze(0)
    expected = compute_isothermal_polynomial_equilibrium(
        lattice=lattice,
        dtype=torch.float64,
        density=density,
        velocity=sample.input.observables["velocity"].unsqueeze(0),
        temperature=torch.full_like(density, float(lattice.reference_temperature)),
    ).squeeze(0)

    torch.testing.assert_close(sample.target.dists["Feq"], expected)


def test_the_levermore_energy_target_needs_a_specific_heat_derived_from_the_physics() -> (
    None
):
    """A compressible pretrain samples density, velocity and temperature; the Levermore
    ``Geq`` also needs ``Cv``, which comes from the physics' gamma and R."""
    target = synthetic_dataset(LEVERMORE_G)[0].target.dists["Geq"]

    assert target.shape == (9, 1, 1)
    assert torch.all(torch.isfinite(target))


def test_the_reference_of_a_learned_closure_keeps_the_settings_of_the_case_closure() -> (
    None
):
    """The targets come from the closure the model replaces, with its solver
    settings."""
    run_cfg = compose_case(
        "flow_around_objects/cylinder",
        [
            "model=learned_closure_mlp_g",
            "++equilibrium_closure.G={type: levermore, atol: 1.0e-4, max_iterations: 20}",
        ],
        task="train_solver",
    )

    resolved = narrow(
        resolve_reference_equilibrium_config(learned_closure(run_cfg, "G")),
        LevermoreClosure,
    )

    assert (resolved.atol, resolved.max_iterations) == (1.0e-4, 20)


def test_the_reference_of_a_learned_shallow_water_closure_is_the_shallow_water_one() -> (
    None
):
    run_cfg = compose_case(
        "shallow_water/lbm_inertial",
        ["model=learned_closure_mlp_f"],
        task="train_solver",
    )

    resolved = narrow(
        resolve_reference_equilibrium_config(learned_closure(run_cfg, "F")),
        PolynomialClosure,
    )

    assert resolved.physics_type == "swe"
