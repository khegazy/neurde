# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The page ``docs/api/core.qmd`` says what its cells do.

The cells run as in ``test_tutorial_cells``, and each test reads the namespace that they
leave. The one plugin of the module is a normalization scheme. Its recipe is a static block of
``docs/tutorials/plugins.qmd``, so the test takes the block out of that page, runs it and
removes what it registered. The test also holds the
numbers that the text of the page states, the refusals that the cells print, the names
that the tables list and the imports that the cells make.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from neurde.api.config import NORMALIZATION_CONFIGS
from neurde.api.core import (
    NORMALIZATION_REGISTRY,
    CellSet,
    ConversionFactors,
    Fields,
    FiniteVolumePopulationModel,
    FixedGauge,
    Gauge,
    Identity,
    InvertibleNormalization,
    Lattice,
    NeurdeContext,
    NormalizationValidationError,
    Numeric,
    PartitionView,
    Patch,
    RecordingPayload,
    Reload,
    ScaleReport,
    SpatialGrid,
    StagingPool,
    StagingSlot,
    TimeAxis,
    ToleranceConfig,
    Units,
    ValidationReport,
    VariableCatalog,
    Variables,
    VelocitySet,
    bgk_stable_tau,
    conversion_factor,
)
from neurde.public import PUBLIC_API
from pydantic import ValidationError
from tests.contracts.test_tutorial_cells import (
    API_GUIDES,
    CELL,
    TUTORIALS,
    run_cells,
)
from tests.support.assertions import narrow
from tests.support.training import trainer_for

PAGE = API_GUIDES / "core.qmd"
MODULE = "neurde.api.core"
SCHEME = "rms"
RECIPE = re.compile(
    rf"^```python\n(# plugin: {SCHEME}\n.*?)^```", re.DOTALL | re.MULTILINE
)


@pytest.fixture(scope="module")
def page() -> dict[str, object]:
    """The namespace that the cells of the page leave."""
    return run_cells(PAGE.read_text(), PAGE.stem)


@pytest.fixture
def scheme() -> Iterator[type[InvertibleNormalization[Any]]]:
    """The normalization scheme of the plugin page, registered for one test."""
    found = RECIPE.findall((TUTORIALS / "plugins.qmd").read_text())
    assert len(found) == 1, "the page holds exactly one normalization recipe"
    namespace: dict[str, object] = {"__name__": f"plugin_{SCHEME}"}
    try:
        exec(compile(found[0], SCHEME, "exec", dont_inherit=True), namespace)  # noqa: S102
        yield cast("type[InvertibleNormalization[Any]]", namespace["Rms"])
    finally:
        if SCHEME in NORMALIZATION_CONFIGS.models:
            NORMALIZATION_CONFIGS.unregister(SCHEME)
        NORMALIZATION_REGISTRY.pop(SCHEME, None)


def test_the_scheme_of_the_plugin_page_is_fitted_and_trains_a_collision(
    scheme: type[InvertibleNormalization[Any]], tmp_path: Path
) -> None:
    """The recorded entropic scale and the features set the two root mean squares."""
    trainer, model = trainer_for(
        "testing/minimal_entropic",
        f"+model.collision.feature_normalization.type={SCHEME}",
        task="train_collision",
        tmp_path=tmp_path,
    )
    norm = narrow(cast("Any", model).feature_norm, scheme)
    assert norm.needs_fit
    # The features of the preset start with `F`, which has no calculator to evaluate.
    samples = list(trainer.train_loader)
    populations = torch.stack([s.input.dists["F"] for s in samples])
    departure = torch.stack(
        [s.target.mesoscopic["entropic_scale"] - 2.0 for s in samples]
    )

    trainer.train(model=model)

    assert not norm.needs_fit
    first = populations[:, :, 0].square().mean().sqrt()
    torch.testing.assert_close(norm.get_buffer("rms")[0], first)
    output = departure.square().mean().sqrt()
    torch.testing.assert_close(norm.get_buffer("output_rms")[0], output)


def test_the_scheme_of_the_plugin_page_is_undone_on_each_side(
    scheme: type[InvertibleNormalization[Any]],
) -> None:
    numeric = Numeric(dtype=torch.float64, device=torch.device("cpu"))
    config = NORMALIZATION_CONFIGS.validate({"type": SCHEME})
    x = torch.tensor([[[3.0, 4.0], [0.0, 0.0]]], dtype=torch.float64)

    norm = scheme(config, channels=2, numeric=numeric)
    norm.observe(x, cells_per_batch=8)
    norm.fit()
    assert norm.get_buffer("rms").tolist() == [12.5**0.5, 1.0]
    torch.testing.assert_close(norm.denormalize(norm.normalize(x)), x)

    two_sided = scheme(config, channels=2, numeric=numeric, output_channels=1)
    y = torch.full((1, 1, 2), 2.0, dtype=torch.float64)
    two_sided.observe(x, y, cells_per_batch=8)
    two_sided.fit()
    ones = two_sided.normalize(y, output=True)
    assert ones.tolist() == [[[1.0, 1.0]]]
    torch.testing.assert_close(two_sided.denormalize(ones.float()), y)


def test_the_page_lists_every_name_of_the_module() -> None:
    text = PAGE.read_text()
    missing = [
        name
        for name in PUBLIC_API[MODULE]
        if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text)
    ]

    assert missing == []
    assert f"holds {len(PUBLIC_API[MODULE])} names" in text


def test_the_cells_import_public_names_only() -> None:
    imported: set[tuple[str, str]] = set()
    for source in CELL.findall(PAGE.read_text()):
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "neurde"
            ):
                imported |= {(node.module or "", alias.name) for alias in node.names}

    assert imported
    for module, name in sorted(imported):
        assert name in PUBLIC_API[module], f"{name} is not public in {module}"


def test_the_velocity_set_and_the_lattice_of_the_page(
    page: dict[str, object],
) -> None:
    d2q9 = narrow(page["d2q9"], VelocitySet)
    lattice = narrow(page["lattice"], Lattice)
    static = narrow(page["static"], Lattice)
    hermite = narrow(page["hermite"], Lattice)
    numeric = narrow(page["numeric"], Numeric)
    cold = numeric.full((1, 1, 1, 1), 0.3)
    third = numeric.full((1, 1, 1, 1), 1 / 3)

    assert (d2q9.name, d2q9.D, d2q9.Q, d2q9.hermite_order) == ("D2Q9", 2, 9, 3)
    assert sum(d2q9.weights) == pytest.approx(1.0, abs=1e-12)
    assert float(lattice.weights(third)[0, 0]) == pytest.approx(4 / 9, abs=1e-12)
    assert float(lattice.weights(cold)[0, 0]) == pytest.approx(0.49, abs=1e-12)
    assert float(lattice.weights(cold).sum()) == pytest.approx(1.0, abs=1e-12)
    assert float(static.weights(cold)[0, 0]) == pytest.approx(4 / 9, abs=1e-12)
    with pytest.raises(NotImplementedError, match="weights only at its reference"):
        hermite.weights(third)


def test_the_numeric_guards_are_those_of_the_precision(
    page: dict[str, object],
) -> None:
    numeric = narrow(page["numeric"], Numeric)
    finfo = torch.finfo(torch.float64)

    assert numeric.eps == finfo.eps
    assert numeric.floor == finfo.tiny
    assert float(numeric.clamp_eps(numeric.zeros((1,)))) == finfo.eps
    assert float(numeric.clamp_floor(numeric.zeros((1,)))) == finfo.tiny


def test_the_units_table_converts_by_the_dimension_of_each_quantity(
    page: dict[str, object],
) -> None:
    table = narrow(page["table"], Units)
    factors = narrow(page["factors"], ConversionFactors)

    assert conversion_factor(table, "velocity") == pytest.approx(factors.C_u)
    assert conversion_factor(table, "density") == pytest.approx(
        factors.C_m / factors.C_x**2
    )
    assert conversion_factor(table, "pressure") == pytest.approx(factors.C_p)
    assert (table["density"].label, table["velocity"].label) == ("kg/m^2", "m/s")
    assert table["mach"].label == "-"
    assert table["mach"].factor is None
    assert table["mass_flux"].label == "kg/(m^2*s)"
    assert narrow(table["mass_flux"].factor, float) == pytest.approx(
        factors.C_m / factors.C_x**2 / factors.C_t
    )


def test_the_conversion_refusals_are_the_ones_the_page_names(
    page: dict[str, object],
) -> None:
    table = narrow(page["table"], Units)

    with pytest.raises(KeyError, match="is dimensionless") as dimensionless:
        conversion_factor(table, "mach")
    with pytest.raises(KeyError, match="is not in the units") as unknown:
        conversion_factor(table, "no_such_quantity")

    assert type(dimensionless.value).__name__ == "DimensionlessConversionError"
    assert type(unknown.value) is KeyError


def test_the_grid_and_the_time_axis_are_the_numbers_of_the_config(
    page: dict[str, object],
) -> None:
    grid = narrow(page["grid"], SpatialGrid)
    axis = narrow(page["axis"], TimeAxis)
    centers = grid.cell_centers(0, device=torch.device("cpu"), dtype=torch.float64)

    assert (grid.counts, grid.lengths, grid.dx, grid.D) == (
        (16, 8),
        (2.0, 1.0),
        0.125,
        2,
    )
    assert centers[0].item() == grid.dx / 2
    assert grid.scaled(length=0.5).lengths == (4.0, 2.0)
    assert grid.lengths == (2.0, 1.0)
    assert (axis.type, axis.steps, axis.dt, axis.end_time) == (
        "adaptive",
        200,
        None,
        0.2,
    )
    assert axis.adaptive


def test_the_patch_pads_the_interior_and_refuses_a_ghost_that_is_not_whole(
    page: dict[str, object],
) -> None:
    patch = narrow(page["patch"], Patch)

    assert (patch.shape, patch.interior, patch.halo) == ((12, 12), (8, 8), 1)
    with pytest.raises(ValueError, match="must fill whole coarse cells"):
        Patch(lo=(2, 2), hi=(6, 6), ratio=2, ghost=3)


def test_the_cell_set_reads_the_cells_of_the_mask(page: dict[str, object]) -> None:
    cells = narrow(page["cells"], CellSet)

    assert cells.index.tolist() == [5, 6, 9, 10]
    assert cells.mask.sum().item() == 4
    assert cells.gather(narrow(page["field"], torch.Tensor)).flatten().tolist() == [
        5.0,
        6.0,
        9.0,
        10.0,
    ]


def test_the_catalog_opens_once_the_variables_are_sealed(
    page: dict[str, object],
) -> None:
    variables = narrow(page["variables"], Variables)
    catalog = narrow(page["catalog"], VariableCatalog)

    assert variables.sealed
    assert catalog.partition_names("observables") == (
        "density",
        "dt",
        "time",
        "time_convection",
        "time_index",
    )
    assert "dt" not in catalog.recorded("observables")
    with pytest.raises(RuntimeError, match="the variables are not sealed"):
        Variables().catalog


def test_the_carrier_refuses_what_the_catalog_does_not_declare(
    page: dict[str, object],
) -> None:
    carrier = narrow(page["carrier"], Fields)
    assignments = cast(dict[str, Callable[[], object]], page["bad_assignments"])
    messages: dict[str, str] = {}
    for name, assign in assignments.items():
        with pytest.raises(KeyError) as caught:
            assign()
        messages[name] = caught.value.args[0]

    assert messages["unknown name"].startswith(
        "Unknown field 'entropy' for partition 'observables'"
    )
    assert messages["wrong partition"] == (
        "Field 'density' belongs to 'observables', not 'dists'"
    )
    assert list(carrier.observables) == ["density", "time"]
    assert list(carrier.dev) == ["scratch", "stats"]
    assert narrow(page["probe"], Fields).catalog is None


def test_a_partition_view_reads_the_leaves_of_its_partition_by_kind(
    page: dict[str, object],
) -> None:
    carrier = narrow(page["carrier"], Fields)
    view = narrow(page["view"], PartitionView)

    assert isinstance(carrier.dev, PartitionView)
    assert view["density"] is carrier.observables["density"]
    assert len(view) == 2
    assert "stats" not in view
    assert list(carrier.dev.tensors()) == ["scratch"]
    assert carrier.dev.bags() == {"stats": {"steps": 3}}
    assert carrier.dev.tensor("scratch").shape == (2,)
    with pytest.raises(TypeError, match="is not a tensor"):
        carrier.dev.tensor("stats")


def test_a_policy_keeps_the_named_leaves_of_a_snapshot(
    page: dict[str, object],
) -> None:
    payload = narrow(page["payload"], RecordingPayload)
    kept = narrow(page["kept"], RecordingPayload)

    assert sorted(payload.observables) == ["density", "time"]
    assert sorted(kept.observables) == ["density"]
    assert tuple(narrow(kept.observables["density"], torch.Tensor).shape) == (
        1,
        1,
        4,
        4,
    )


def test_a_one_slot_pool_waits_for_the_release_of_its_slot(
    page: dict[str, object],
) -> None:
    slot = narrow(page["slot"], StagingSlot)
    pool = narrow(page["pool"], StagingPool)

    # The last line of the cell took the released slot back, so the pool is empty.
    assert slot.held
    assert pool.acquire() is None
    slot.release()
    assert not slot.held
    assert pool.acquire() is slot
    assert narrow(page["buffer"], torch.Tensor).tolist() == [0.0, 1.0, 2.0]


def test_the_moments_of_the_finite_volume_model_sum_the_populations_of_the_page(
    page: dict[str, object],
) -> None:
    model = narrow(page["model"], FiniteVolumePopulationModel)
    nodes = narrow(page["nodes"], Lattice)
    populations = cast(dict[str, torch.Tensor], page["populations"])
    sums = {
        moment.name: moment.evaluate(populations, nodes.velocities).flatten()
        for moment in model.moments
    }

    assert model.labels == ("ft", "gt")
    assert model.carrier("density") == "ft"
    assert model.energy_label == "gt"
    assert sums["density"].tolist() == pytest.approx([2.0], abs=1e-12)
    assert sums["momentum_density"].tolist() == pytest.approx([0.0, 0.0], abs=1e-12)
    assert sums["energy_density"].tolist() == pytest.approx([2.5], abs=1e-12)


def test_the_gauge_gives_the_frame_and_the_nodes_the_page_prints(
    page: dict[str, object],
) -> None:
    lattice = narrow(page["lattice"], Lattice)
    d2q9 = narrow(page["d2q9"], VelocitySet)
    velocity = narrow(page["velocity"], torch.Tensor)
    temperature = narrow(page["temperature"], torch.Tensor)
    fixed = FixedGauge(d2q9.reference_temperature)

    assert fixed.reference_temperature == d2q9.reference_temperature
    assert float(fixed.variance(temperature)) == pytest.approx(
        d2q9.reference_temperature
    )
    assert fixed.frame(velocity, temperature).velocity.abs().max() == 0.0
    at_rest = fixed.nodes(lattice, velocity, temperature)
    assert at_rest.shape == (1, 9, 2, 1, 1)
    assert at_rest[0, 1, :, 0, 0].tolist() == pytest.approx([0.0, 1.0])
    assert torch.allclose(at_rest[0, :, :, 0, 0], lattice.velocities)
    with pytest.raises(TypeError, match="abstract"):
        Gauge()  # ty: ignore[abstract-class-instantiation]


def test_the_context_of_the_run_is_what_the_page_prints(
    page: dict[str, object],
) -> None:
    context = narrow(page["context"], NeurdeContext)
    mine = narrow(page["mine"], Identity)
    other = narrow(page["other"], Identity)

    assert context.grid.counts == (16,)
    assert context.time.type == "adaptive"
    assert context.numeric.dtype == torch.float64
    assert context.variables.sealed
    assert context.units.sealed
    assert not context.in_solver_units
    assert context.physics_cls.__name__ == "FiniteVolumeCompressibleFluids"
    assert mine == context.identity
    assert len(mine.key) == 8
    assert mine.control is None
    assert other.physics == mine.physics
    assert other.numerics == mine.numerics
    assert other.generator != mine.generator
    assert other.key != mine.key


def test_the_scale_report_holds_the_factors_of_the_units_cell(
    page: dict[str, object],
) -> None:
    report = narrow(page["report"], ScaleReport)
    factors = narrow(page["factors"], ConversionFactors)

    assert report.conversion == factors
    assert report.density_reference == pytest.approx(factors.C_rho)
    assert report.similarity.reynolds == pytest.approx(100.0)
    assert report.similarity.mach == pytest.approx(0.1)
    assert report.discretization_mode == "given"


def test_the_config_models_of_the_scales_cell_refuse_what_the_page_says(
    page: dict[str, object],
) -> None:
    refusals = cast(dict[str, Callable[[], object]], page["refusals"])
    messages: dict[str, str] = {}
    for name, build in refusals.items():
        with pytest.raises(ValidationError) as caught:
            build()
        messages[name] = caught.value.errors()[0]["msg"]

    assert messages == {
        "compressibility of 1.5": "Input should be less than 1",
        "an unknown knob": "Extra inputs are not permitted",
    }


def test_the_stable_tau_rises_with_the_speed_and_a_flow_past_the_margin_is_refused(
    page: dict[str, object],
) -> None:
    lattice = narrow(page["lattice"], Lattice)
    tolerance = narrow(page["tolerance"], ToleranceConfig)

    assert bgk_stable_tau(lattice, 0.03, tolerance) == pytest.approx(0.5001, abs=1e-4)
    assert bgk_stable_tau(lattice, 0.1, tolerance) == pytest.approx(0.519, abs=1e-3)
    assert bgk_stable_tau(
        lattice, 0.25, ToleranceConfig(stability_margin=1.0)
    ) == pytest.approx(0.5786, abs=1e-4)
    with pytest.raises(ValueError, match="above the 0.5 of the stable speed 0.4226"):
        bgk_stable_tau(lattice, 0.25, tolerance)
    with pytest.raises(ValueError, match="above the stable speed 0.4226"):
        bgk_stable_tau(lattice, 0.45, ToleranceConfig(stability_margin=1.0))


def test_a_report_with_a_failed_row_raises_with_the_table_in_the_message(
    page: dict[str, object],
) -> None:
    validation = narrow(page["validation"], ValidationReport)
    scales = narrow(page["report"], ScaleReport)

    assert validation.plan is scales
    assert [row.status for row in validation.results] == ["PASS", "FAIL"]
    assert validation.failed
    assert not validation.warned
    with pytest.raises(NormalizationValidationError, match="FAILED: Re") as caught:
        validation.raise_if_failed()
    assert validation.render_console() in str(caught.value)
    assert issubclass(NormalizationValidationError, RuntimeError)


def test_a_case_that_names_another_system_than_the_dataset_is_refused(
    page: dict[str, object],
) -> None:
    reload = narrow(page["reload"], Reload)

    assert reload.units.system == "CGS"
    assert reload.characteristic_scales is None
    with pytest.raises(ValueError, match="units: inherit"):
        Reload.from_dataset(
            case_units="SI",
            stored_units="CGS",
            characteristic_scales=None,
            dataset_label="demo",
        )


def test_the_composed_carrier_takes_the_precision_of_the_context(
    page: dict[str, object],
) -> None:
    context = narrow(page["context"], NeurdeContext)
    table = narrow(page["table"], Units)
    density = cast(Any, page["density"])

    assert density.shape == (1, 1, 16)
    assert str(density.dtype) == "float64"
    assert context.numeric.dtype == torch.float64
    assert conversion_factor(context.units, "density") == 1.0
    assert float(density.max()) * conversion_factor(table, "density") == pytest.approx(
        1.2
    )
    assert page["solver"] is not None
