# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Field panel and axis-label helpers:

`neurde/viz/rollout/fields.py`.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from neurde.fields.constants import VECTOR_OBSERVABLES
from neurde.fields.variables.catalog import build_variable_catalog
from neurde.fields.variables.spec import VariableSpec
from neurde.viz.rollout.fields import (
    FIELD_SYMBOLS,
    FieldPanel,
    apply_derivative,
    expand_field_panels,
    field_axis_label,
    field_panel_title,
    gradient_magnitude,
    video_panel_label,
)
from tests.support import strategies as st_k


@pytest.mark.parametrize("field", sorted(VECTOR_OBSERVABLES))
def test_every_vector_observable_has_symbolic_component_titles(field: str) -> None:
    titles = [field_panel_title(field, c) for c in (0, 1, 2)]

    assert all(t.startswith("$") and t.endswith("$") for t in titles)
    assert [t.rsplit("_", 1)[1] for t in titles] == ["x$", "y$", "z$"]


def test_vector_component_titles_and_axis_labels() -> None:
    assert field_panel_title("velocity", 0) == r"$u_x$"
    assert field_panel_title("velocity", 1) == r"$u_y$"
    assert field_panel_title(FieldPanel("magnetic_field", 2)) == r"$B_z$"

    assert field_axis_label("velocity", 0) == r"$u$"
    assert field_axis_label("velocity", 1) == r"$u_y$"
    assert field_axis_label("magnetic_field", 0) == r"$B$"


def test_scalar_field_labels() -> None:
    assert field_panel_title("density") == "Density"
    assert field_axis_label("pressure") == r"$p$"


def test_panels_expand_with_the_dimension() -> None:
    panels = expand_field_panels(["velocity", "density"], dimension=2)

    assert panels == (
        FieldPanel("velocity", 0),
        FieldPanel("velocity", 1),
        FieldPanel("density", 0),
    )


def test_panels_follow_the_catalogs_layout_for_a_custom_vector() -> None:
    catalog = build_variable_catalog(
        (
            VariableSpec(
                name="custom_vector",
                partition="observables",
                components=3,
                owner="test",
            ),
        )
    )

    panels = expand_field_panels(["custom_vector"], dimension=2, catalog=catalog)

    assert panels == (FieldPanel("custom_vector", 0), FieldPanel("custom_vector", 1))


def test_every_field_symbol_is_a_scalar_axis_label_and_a_vector_component_title() -> (
    None
):
    for field, symbol in FIELD_SYMBOLS.items():
        assert field_axis_label(field) == f"${symbol}$"
    assert field_panel_title("momentum_density", 1) == "$j_y$"


def test_a_field_without_a_symbol_is_labelled_by_its_name() -> None:
    assert field_axis_label("mach") == "mach"


@pytest.mark.parametrize(
    ("field", "title"),
    [
        ("height", "Height"),
        ("energy_density", "Energy density"),
        ("divergence_b", "Divergence b"),
    ],
)
def test_a_scalar_title_is_its_name_capitalised(field: str, title: str) -> None:
    assert field_panel_title(field) == title


# --- gradient fields -----------------------------------------------------------------


def test_a_gradient_request_is_a_typed_panel_of_the_recorded_field() -> None:
    panels = expand_field_panels(["density", "grad:pressure", "velocity"], dimension=2)

    assert panels == (
        FieldPanel("density"),
        FieldPanel("pressure", derivative="gradient_magnitude"),
        FieldPanel("velocity", 0),
        FieldPanel("velocity", 1),
    )


def test_the_gradient_of_a_vector_field_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="'velocity' is a vector field") as refused:
        expand_field_panels(["grad:velocity"], dimension=2)

    assert "grad:velocity" in str(refused.value)


def test_a_gradient_of_a_custom_vector_in_the_catalog_is_refused() -> None:
    catalog = build_variable_catalog(
        (
            VariableSpec(
                name="custom_vector",
                partition="observables",
                components=3,
                owner="test",
            ),
        )
    )

    with pytest.raises(ValueError, match="'custom_vector' is a vector field"):
        expand_field_panels(["grad:custom_vector"], dimension=2, catalog=catalog)


def test_a_gradient_of_a_three_dimensional_rollout_is_refused() -> None:
    with pytest.raises(ValueError, match="1-D and 2-D rollouts, not 3-D"):
        expand_field_panels(["grad:density"], dimension=3)


def test_a_gradient_panel_is_titled_with_the_symbol_of_its_field() -> None:
    panel = FieldPanel("density", derivative="gradient_magnitude")

    assert field_panel_title(panel) == r"$|\nabla \rho|$"
    assert field_axis_label(panel) == r"$|\nabla \rho|$"
    assert field_panel_title(FieldPanel("height", derivative="gradient_magnitude")) == (
        r"$|\nabla h|$"
    )


def test_a_gradient_of_a_field_without_a_symbol_is_titled_by_its_name() -> None:
    panel = FieldPanel("energy_density", derivative="gradient_magnitude")

    assert field_panel_title(panel) == r"$|\nabla \mathrm{energy\_density}|$"


def test_a_gradient_panel_has_a_short_label_in_a_video_and_a_file_stem() -> None:
    panel = FieldPanel("density", derivative="gradient_magnitude")

    assert video_panel_label(panel) == "grad density"
    assert panel.name == "grad_density"
    assert video_panel_label(FieldPanel("velocity", 1)) == "$u_y$"


def test_the_gradient_of_a_ramp_is_its_slope() -> None:
    x = np.linspace(0.0, 2.0, 9)

    np.testing.assert_allclose(gradient_magnitude(3.0 * x + 1.0, (x,)), 3.0)


def test_a_descending_ramp_has_a_positive_magnitude() -> None:
    x = np.linspace(0.0, 2.0, 9)

    magnitude = gradient_magnitude(-3.0 * x, (x,))

    np.testing.assert_allclose(magnitude, 3.0)


def test_unequal_spacings_along_the_axes_give_the_physical_magnitude() -> None:
    """A plane ``2 y + 3 x`` on cells 0.1 apart in ``y`` and 0.5 in ``x``."""
    y = 0.1 * np.arange(5)
    x = 0.5 * np.arange(7)
    plane = 2.0 * y[:, None] + 3.0 * x[None, :]

    np.testing.assert_allclose(gradient_magnitude(plane, (y, x)), np.hypot(2.0, 3.0))


def test_cells_that_are_not_evenly_spaced_are_differenced_on_their_centres() -> None:
    """``x**2`` has the derivative ``2 x`` at an interior cell of any spacing."""
    x = np.array([0.0, 0.1, 0.3, 0.7, 1.5, 2.0])

    magnitude = gradient_magnitude(x**2, (x,))

    np.testing.assert_allclose(magnitude[1:-1], 2.0 * x[1:-1])


def test_a_nan_cell_stays_nan_and_spreads_to_its_neighbours_along_each_axis() -> None:
    field = np.arange(25.0).reshape(5, 5)
    field[2, 2] = np.nan
    coordinates = (np.arange(5.0), np.arange(5.0))

    magnitude = gradient_magnitude(field, coordinates)

    nan_cells = {(2, 2), (1, 2), (3, 2), (2, 1), (2, 3)}
    assert {tuple(i) for i in np.argwhere(np.isnan(magnitude))} == nan_cells


def test_the_gradient_of_a_constant_is_zero() -> None:
    x = np.linspace(0.0, 1.0, 6)

    magnitude = gradient_magnitude(np.full((4, 6), 2.5), (np.arange(4.0), x))

    np.testing.assert_allclose(magnitude, 0.0, atol=1e-12)


@pytest.mark.property
@settings(max_examples=30)
@given(
    slope_x=st_k.finite_floats(-5.0, 5.0),
    slope_y=st_k.finite_floats(-5.0, 5.0),
)
def test_a_plane_has_the_same_gradient_magnitude_in_every_cell(
    slope_x: float, slope_y: float
) -> None:
    x = np.linspace(0.0, 1.5, 6)
    y = np.linspace(0.0, 1.0, 4)
    plane = slope_y * y[:, None] + slope_x * x[None, :]

    magnitude = gradient_magnitude(plane, (y, x))

    np.testing.assert_allclose(magnitude, np.hypot(slope_x, slope_y), atol=1e-9)


def test_cell_centres_that_do_not_match_the_field_are_refused() -> None:
    with pytest.raises(ValueError, match="no cell centres"):
        gradient_magnitude(np.ones((4, 6)), (np.arange(6.0), np.arange(4.0)))


def test_a_panel_without_a_derivative_keeps_the_recorded_field() -> None:
    values = np.arange(6.0)

    result = apply_derivative(values, FieldPanel("density"), (np.arange(6.0),))

    assert result is values
