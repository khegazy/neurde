# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/calculators`: what a calculator declares is what it does.

A calculator names the fields it reads (:class:`Input`) and emits (:class:`Output`, a
label and a tensor kind); the channel count a learned model sizes its first layer from
comes from that declaration alone. These tests hold the declaration to the computation,
which is what a hand-kept table of channel counts could not.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from neurde.calculators import Calculator, ChannelDims, build_calculator
from neurde.calculators.base import Kind
from neurde.calculators.composite import populations_read
from neurde.calculators.macroscopic import Vorticity, sonic_mach
from neurde.calculators.populations import NonEquilibrium
from neurde.calculators.registry import CALCULATOR_REGISTRY, register_calculator
from neurde.calculators.stencil import shifted_partials
from neurde.config.components.calculators import (
    CALCULATOR_CONFIGS,
    CalculatorConfig,
    CurrentDensityConfig,
    DepartureMomentsConfig,
    DilatationConfig,
    HellingerConfig,
    HfunctionConfig,
    MagneticFieldGradientsConfig,
    MomentumFluxTensorConfig,
    NeqConfig,
    PermeabilityConfig,
    PorosityGradientConfig,
    VorticityConfig,
)
from neurde.fields import Fields
from neurde.units.table import Units
from neurde.utils.differences import curl
from tests.support.cases import compose_case
from tests.support.contexts import case_context
from tests.support.fields import linear_ramp_field
from tests.support.physics import lattice
from tests.support.solvers import solver_for

NX, NY = 8, 6
DIMS = ChannelDims(D=2, Q=9)

CONFIGS: list[CalculatorConfig] = [
    NeqConfig(),
    NeqConfig(variations=["abs", "L1", "L2"]),
    DepartureMomentsConfig(),
    DepartureMomentsConfig(variations=["m4", "rms"]),
    HellingerConfig(),
    HfunctionConfig(),
    HfunctionConfig(variations=["abs"]),
    MomentumFluxTensorConfig(),
    MomentumFluxTensorConfig(variations=["trace", "deviatoric", "L1", "L2"]),
    VorticityConfig(),
    VorticityConfig(variations=["abs"]),
    CurrentDensityConfig(),
    DilatationConfig(),
    DilatationConfig(variations=["abs"]),
    PorosityGradientConfig(),
    PermeabilityConfig(),
    PermeabilityConfig(open_cutoff=0.1, variations=["abs"]),
    MagneticFieldGradientsConfig(),
]


def test_every_config_tag_has_a_registered_calculator_and_back() -> None:
    assert set(CALCULATOR_CONFIGS.models) == set(CALCULATOR_REGISTRY)
    for label, cls in CALCULATOR_REGISTRY.items():
        assert cls.label == label
        assert CALCULATOR_CONFIGS.models[label] is cls.Config
        assert cls.Config.model_fields["type"].default == label


@pytest.fixture(scope="module")
def fields_and_solver() -> tuple[Fields, Any]:
    solver = solver_for(
        "testing/minimal_mhd", f"discretization.spatial.grid=[{NX},{NY}]"
    )
    d2q9 = lattice("D2Q9")
    generator = torch.Generator().manual_seed(0)
    weights = d2q9.static_weights.to(torch.float64).view(1, 9, 1, 1)
    Feq = weights * (1.0 + 0.1 * torch.rand(1, 1, NX, NY, generator=generator).double())
    F = Feq * (
        1.0 + 0.05 * (torch.rand(1, 9, NX, NY, generator=generator).double() - 0.5)
    )
    fields = Fields.build(
        catalog=None,
        dists={"F": F, "Feq": Feq},
        observables={
            "velocity": linear_ramp_field((NX, NY)),
            "magnetic_field": linear_ramp_field((NX, NY)),
            "porosity": 0.5
            + 0.4 * torch.rand(1, 1, NX, NY, generator=generator).double(),
            "temperature": torch.full(
                (1, 1, NX, NY),
                d2q9.reference_temperature,
                dtype=torch.float64,
            ),
        },
    )
    return fields, solver


@pytest.mark.parametrize("featurize", [False, True])
@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: repr(c)[:60])
def test_the_declared_outputs_are_the_computed_ones(
    config: CalculatorConfig, featurize: bool, fields_and_solver: tuple[Fields, Any]
) -> None:
    """Same labels in the same order, and the channel count the kind says."""
    fields, solver = fields_and_solver
    calc = build_calculator(config, featurize=featurize)

    out = calc.compute(fields, solver)

    assert list(out) == calc.labels()
    for output in calc.outputs():
        shape = out[output.label].shape
        stored_as_matrix = output.kind.is_matrix and not featurize
        computed = shape[1] * shape[2] if stored_as_matrix else shape[1]
        expected = output.channels(DIMS, featurized=featurize)
        assert computed == expected, (
            f"{output.label}: declared {output.kind} = {expected} channels, "
            f"computed {computed}"
        )


@pytest.mark.parametrize(
    "config",
    [
        NeqConfig(variations=["L1", "L2"]),
        MomentumFluxTensorConfig(variations=["trace", "L1", "L2"]),
    ],
    ids=["vector", "matrix"],
)
def test_a_scalar_output_has_one_channel_and_no_further_axis(
    config: CalculatorConfig, fields_and_solver: tuple[Fields, Any]
) -> None:
    """A norm of a matrix field is a scalar field of shape ``(B, 1, *spatial)``."""
    fields, solver = fields_and_solver
    calc = build_calculator(config)

    out = calc.compute(fields, solver)

    scalars = [o.label for o in calc.outputs() if o.kind is Kind.SCALAR]
    assert len(scalars) >= 2
    for label in scalars:
        assert out[label].shape == (1, 1, NX, NY), label


def test_a_calculator_reading_what_the_fields_lack_says_which(
    fields_and_solver: tuple[Fields, Any],
) -> None:
    _, solver = fields_and_solver
    fields = Fields.build(catalog=None, dists={"F": torch.ones(1, 9, 4, 4)})

    with pytest.raises(KeyError, match=r"'neq'.*dists\.Feq"):
        Calculator([NeqConfig()]).compute(fields, solver)


def test_a_stored_base_field_is_reduced_not_recomputed(
    fields_and_solver: tuple[Fields, Any],
) -> None:
    """A dataset that stores ``Fneq`` gives its reductions without ``F`` or ``Feq``."""
    _, solver = fields_and_solver
    stored = torch.randn(1, 9, 4, 4, dtype=torch.float64)
    fields = Fields.build(catalog=None, dists={"Fneq": stored})
    composite = Calculator([NeqConfig(variations=["L2"])])

    out = composite.compute_missing(fields, solver, partition="dists")

    torch.testing.assert_close(
        out["Fneq_L2"], torch.linalg.norm(stored, dim=1, keepdim=True)
    )


def test_features_keep_the_order_the_config_lists() -> None:
    """The channel order is the config's, not a sort of the names: renaming a calculator
    must not move a trained network's inputs."""
    composite = Calculator(
        [
            "vorticity",
            NeqConfig(variations=["L2"]),
            "density",
            DepartureMomentsConfig(variations=["rms", "m3"]),
        ],
        featurize=True,
    )

    assert composite.feature_labels == [
        "vorticity",
        "Fneq_L2",
        "density",
        "departure_moments_rms",
        "departure_moments_m3",
    ]


def test_two_calculators_do_not_emit_the_same_label() -> None:
    """
    The current of the umbrella ``mhd_b_gradients`` is the ``current`` calculator's:

    listing both would overwrite one with the other and give a model the feature twice.
    """
    with pytest.raises(ValueError, match=r"emit \['current'\] more than once"):
        Calculator(["current", MagneticFieldGradientsConfig()])
    with pytest.raises(ValueError, match=r"emit \['vorticity'\] more than once"):
        Calculator(["vorticity", VorticityConfig()])


def test_a_population_calculator_takes_the_composites_population() -> None:
    composite = Calculator([NeqConfig(), "hellinger"], dist_label="G")

    assert composite.labels() == ["Gneq", "hellinger"]
    assert {i.name for c in composite.calculators for i in c.requires()} == {"G", "Geq"}


def test_the_mach_number_is_one_channel_per_sample() -> None:
    """``(B, 1, *spatial)``, whatever the batch: a missing channel axis made a batch of
    ``B`` samples broadcast against itself into ``(B, B, ...)``."""
    velocity = torch.ones(3, 2, 4, 4, dtype=torch.float64)
    density = torch.ones(3, 1, 4, 4, dtype=torch.float64)
    pressure = torch.full((3, 1, 4, 4), 4.0, dtype=torch.float64)
    ratio = torch.tensor(1.0, dtype=torch.float64)

    mach = sonic_mach(velocity, density, pressure, ratio)

    assert mach.shape == (3, 1, 4, 4)
    torch.testing.assert_close(mach, torch.full_like(mach, (2.0 / 4.0) ** 0.5))


def test_a_curl_in_three_dimensions_has_three_components() -> None:
    """A rigid rotation ``u = w x r`` has curl ``2 w``, every component of it; the
    lattice curl once summed the three signed components into one channel."""
    d3q27 = lattice("D3Q27")
    n = 8
    grid = torch.meshgrid(*[torch.arange(n, dtype=torch.float64)] * 3, indexing="ij")
    omega = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    x, y, z = grid
    velocity = torch.stack(
        [
            omega[1] * z - omega[2] * y,
            omega[2] * x - omega[0] * z,
            omega[0] * y - omega[1] * x,
        ]
    )[None]
    velocities = d3q27.velocities.to(torch.long)
    shifts = [
        (grid[a].long().unsqueeze(0) + velocities[:, a].view(-1, 1, 1, 1)) % n
        for a in range(3)
    ]

    rotation_curl = curl(shifted_partials(velocity, d3q27, shifts), 3)

    assert Kind.PSEUDOVECTOR.channels(ChannelDims(D=3, Q=27), featurized=False) == 3
    assert rotation_curl.shape[1] == 3
    inside = rotation_curl[:, :, 2:-2, 2:-2, 2:-2]
    expected = (2.0 * omega).view(1, 3, 1, 1, 1).expand_as(inside)
    torch.testing.assert_close(inside, expected, rtol=1e-10, atol=1e-10)


def test_a_calculator_cannot_be_registered_under_a_tag_its_config_does_not_carry() -> (
    None
):
    with pytest.raises(ValueError, match="registered as 'vorticity' but .*'neq'"):

        @register_calculator("vorticity")
        class Mislabelled(NonEquilibrium):
            pass

    assert CALCULATOR_REGISTRY["vorticity"] is Vorticity


def test_a_field_absent_from_the_partition_is_computed(
    fields_and_solver: tuple[Fields, Any],
) -> None:
    fields, solver = fields_and_solver
    composite = Calculator([NeqConfig(variations=["L2"])])

    out = composite.compute_missing(fields, solver, partition="dists")

    expected = torch.linalg.norm(
        fields.dists["F"] - fields.dists["Feq"], dim=1, keepdim=True
    )
    torch.testing.assert_close(out["Fneq_L2"], expected)


def test_the_populations_an_input_list_reads_are_its_names_and_what_its_calculators_require():
    entries = [
        "F",
        NeqConfig(variations=["L2"]),
        "departure_moments",
        DepartureMomentsConfig(dist_label="G"),
    ]

    assert populations_read(entries) == {"F", "Feq", "G", "Geq"}
    assert populations_read([]) == set()


def minimal_units() -> Units:
    """The unit table of ``testing/minimal``: the core quantities and its physics'."""
    return case_context(compose_case("testing/minimal")).units


def test_a_variable_converts_only_when_the_unit_table_gives_it_a_dimension() -> None:
    """
    Only a variable that the unit table gives a dimension converts.

    ``vorticity`` and ``porosity_gradient`` have a dimension and ``hellinger`` is a listed
    pure number: only the first two convert. ``Fneq`` converts as the derived copy of
    the population ``F`` that the physics declares.
    """
    calculator = Calculator(
        [VorticityConfig(), HellingerConfig(), NeqConfig(), PorosityGradientConfig()]
    )

    policy = {
        spec.name: spec.frame_policy
        for spec in calculator.variables(2, minimal_units())
    }

    assert policy == {
        "vorticity": "convert",
        "hellinger": "passthrough",
        "Fneq": "convert",
        "porosity_gradient": "convert",
    }


def test_a_calculator_that_differentiates_says_that_it_is_not_pointwise() -> None:
    """
    A calculator whose code, or the code of a class it extends, reads the host's
    spatial derivative looks at the neighbours of a cell.

    A learned closure with such a feature is not cell-local, so the calculator has to
    say it.
    """
    import inspect

    for label, calculator in CALCULATOR_REGISTRY.items():
        differentiates = any(
            "host_partials" in inspect.getsource(base)
            for base in calculator.__mro__
            if base.__module__.startswith("neurde.calculators")
        )
        assert calculator.pointwise != differentiates, label
