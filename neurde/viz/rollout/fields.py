# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The macroscopic fields a rollout visualization draws, and the names it gives them.

The file holds the field order, the symbols and the labels. It holds the ``FieldPanel`` that
names one plot panel. It also holds the gradient magnitude that a panel can show instead of its
field.

The file is separate because ``neurde.viz.rollout.context``, the snapshot, the video, the forecast
and the figure builders in ``neurde.viz.figures.build.snapshot`` all import it. It imports no
rollout reader, so the figure builders do not depend on the readers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import torch

from neurde.fields.constants import VECTOR_OBSERVABLES
from neurde.fields.variables.catalog import VariableCatalog
from neurde.utils.layout import SPATIAL_AXIS_NAMES
from neurde.utils.tensor import tensor_to_numpy
from neurde.viz.figures.scale import Derivative

Tensor = torch.Tensor

OBSERVABLE_FIELD_ORDER = (
    "height",
    "density",
    "velocity",
    "momentum_density",
    "magnetic_field",
    "pressure",
    "temperature",
)

# Axis/title labels for the two recorded time channels.
TIME_CONVECTION_LABEL = r"$t_\mathrm{conv}$"
TIME_PHYSICAL_LABEL = "t"

# The request ``grad:<field>`` asks for the gradient magnitude of the recorded
# ``<field>`` (a scalar observable), computed from its slab.
GRADIENT_PREFIX = "grad:"

# The LaTeX symbol of each field: axis labels, component titles (``$u_x$``) and derived
# titles (``$|\nabla \rho|$``) are built from it.
FIELD_SYMBOLS: Mapping[str, str] = MappingProxyType(
    {
        "density": r"\rho",
        "height": "h",
        "velocity": "u",
        "momentum_density": "j",
        "magnetic_field": "B",
        "pressure": "p",
        "temperature": "T",
    }
)
assert VECTOR_OBSERVABLES <= FIELD_SYMBOLS.keys()


def time_axis_label(result: Mapping[str, object]) -> str:
    """
    Return the label of the clock that a snapshot dict was built against.

    Args:
        result: The snapshot dict. Its ``time_label`` entry names the clock.

    Returns:
        The ``time_label`` entry, or the convective-time label when the entry is absent.
    """
    return str(result.get("time_label", TIME_CONVECTION_LABEL))


@dataclass(frozen=True, slots=True)
class FieldPanel:
    """
    One plot panel: a grouped field name and an optional component channel.

    With ``derivative`` the panel shows that quantity of the recorded field and not the field
    itself. ``"gradient_magnitude"`` shows ``|∇ field|``.

    Args:
        field: The grouped observable name.
        channel: The component of a vector field.
        derivative: The quantity of the field that the panel shows. ``None`` shows the field.
    """

    field: str
    channel: int = 0
    derivative: Derivative | None = None

    @property
    def name(self) -> str:
        """The file stem: the field name, or ``grad_<field>`` for a gradient."""
        if self.derivative is None:
            return self.field
        return f"grad_{self.field}"


def _coerce_panel(field: str | FieldPanel, channel: int) -> FieldPanel:
    if isinstance(field, FieldPanel):
        return field
    return FieldPanel(field, channel)


def _declared_components(field: str, catalog: VariableCatalog | None) -> int:
    """The components the catalog declares for the observable *field*, 1 if none."""
    spec = None if catalog is None else catalog.get(field, "observables")
    return 1 if spec is None else spec.components


def _is_vector_observable(field: str, catalog: VariableCatalog | None = None) -> bool:
    return _declared_components(field, catalog) > 1 or field in VECTOR_OBSERVABLES


def _vector_panel_count(
    field: str,
    *,
    dimension: int,
    catalog: VariableCatalog | None = None,
) -> int:
    components = _declared_components(field, catalog)
    if components > 1 and dimension >= 2:
        return min(components, dimension)
    if field in VECTOR_OBSERVABLES and dimension >= 2:
        return dimension
    return 0


def _component_latex(symbol: str, channel: int) -> str:
    return rf"${symbol}_{SPATIAL_AXIS_NAMES[channel]}$"


def _gradient_latex(field: str) -> str:
    symbol = FIELD_SYMBOLS.get(field) or rf"\mathrm{{{field.replace('_', r'\_')}}}"
    return rf"$|\nabla {symbol}|$"


def _gradient_panel(
    request: str, *, dimension: int, catalog: VariableCatalog | None
) -> FieldPanel:
    """Return the panel of ``grad:<field>``, or raise for a vector or a 3-D rollout."""
    field = request.removeprefix(GRADIENT_PREFIX)
    if _is_vector_observable(field, catalog):
        raise ValueError(
            f"{request!r}: the gradient magnitude is of a scalar observable and "
            f"{field!r} is a vector field (vector fields: {sorted(VECTOR_OBSERVABLES)})"
        )
    if dimension > 2:
        raise ValueError(
            f"{request!r}: gradient fields are drawn for 1-D and 2-D rollouts, not "
            f"{dimension}-D"
        )
    return FieldPanel(field, derivative="gradient_magnitude")


def expand_field_panels(
    fields: Sequence[str | FieldPanel],
    *,
    dimension: int,
    catalog: VariableCatalog | None = None,
) -> tuple[FieldPanel, ...]:
    """
    Turn field names into panels and expand each vector by its spatial component.

    ``grad:<field>`` is the gradient magnitude of the scalar observable ``<field>``. A request for
    the gradient of a vector field, or of a rollout of more than two dimensions, raises a
    ``ValueError``.

    Args:
        fields: The field names or panels. A panel passes through unchanged.
        dimension: The number of spatial dimensions of the rollout.
        catalog: The variable catalog that declares the components of an observable. ``None`` treats
            only the names in ``VECTOR_OBSERVABLES`` as vectors.

    Returns:
        The panels, with one panel per component of a vector field when ``dimension >= 2``.
    """
    panels: list[FieldPanel] = []
    for item in fields:
        if isinstance(item, FieldPanel):
            panels.append(item)
        elif item.startswith(GRADIENT_PREFIX):
            panels.append(_gradient_panel(item, dimension=dimension, catalog=catalog))
        else:
            n_components = _vector_panel_count(
                item, dimension=dimension, catalog=catalog
            )
            if n_components >= 2:
                panels.extend(FieldPanel(item, c) for c in range(n_components))
            else:
                panels.append(FieldPanel(item, 0))
    return tuple(panels)


def present_observable_fields(result: Mapping[str, object]) -> list[str]:
    """
    Return the preferred observable keys that exist in a snapshot or result dict.

    Args:
        result: The snapshot or result dict.

    Returns:
        The keys of ``OBSERVABLE_FIELD_ORDER`` that *result* holds, in that order.
    """
    return [name for name in OBSERVABLE_FIELD_ORDER if name in result]


def snapshot_panel_data(
    snapshot: Mapping[str, Tensor],
    panel: FieldPanel,
    *,
    catalog: VariableCatalog | None = None,
) -> Tensor:
    """
    Index ``snapshot[field]`` with ``channel`` when ``field`` is a vector.

    The result is the recorded field of *panel*. :func:`apply_derivative` turns it into what a
    panel with a ``derivative`` shows.

    Args:
        snapshot: The snapshot tensors by field name.
        panel: The panel to read.
        catalog: The variable catalog that declares the components of an observable. ``None`` treats
            only the names in ``VECTOR_OBSERVABLES`` as vectors.

    Returns:
        The component of the field, or the whole field for a scalar.
    """
    data = snapshot[panel.field]
    if _is_vector_observable(panel.field, catalog) and data.ndim >= 3:
        return data[panel.channel]
    return data


def to_numpy(values: Tensor | np.ndarray) -> np.ndarray:
    """
    Convert a tensor to a NumPy array.

    Args:
        values: A tensor or an array.

    Returns:
        The array. An array passes through unchanged.
    """
    if isinstance(values, Tensor):
        return tensor_to_numpy(values)
    return values


def gradient_magnitude(
    values: np.ndarray, coordinates: Sequence[np.ndarray]
) -> np.ndarray:
    """
    Return ``|∇ values|`` of a cell-centred field. It is never negative.

    It is the numerical Schlieren ``|∇ρ|`` of any scalar. ``coordinates[i]`` holds the physical
    cell centres along axis ``i`` of ``values``, one per cell. They need not be evenly spaced. Each
    partial derivative is :func:`numpy.gradient`. It uses second-order central differences between
    the neighbours of a cell and first-order one-sided differences at the two cells of an edge.

    A NaN cell, an inactive region, stays NaN. It also makes its neighbours along each axis NaN,
    because the cells whose difference reads it are NaN. So the NaN region is one cell wider than the
    mask. The function masks the cell itself explicitly, because a central difference never reads it.

    Args:
        values: The field, with one axis per entry of *coordinates*.
        coordinates: The cell centres along each axis of *values*.

    Returns:
        The magnitude, same shape as *values*.

    Raises:
        ValueError: If the shape of *values* differs from the lengths of *coordinates*.
    """
    shape = tuple(len(c) for c in coordinates)
    if values.shape != shape:
        raise ValueError(
            f"a field of shape {values.shape} has no cell centres {shape} along its axes"
        )
    partials = np.gradient(values, *coordinates)
    if values.ndim == 1:
        partials = [partials]
    magnitude = np.sqrt(sum(np.square(partial) for partial in partials))
    return np.where(np.isnan(values), np.nan, magnitude)


def apply_derivative(
    values: np.ndarray, panel: FieldPanel, coordinates: Sequence[np.ndarray]
) -> np.ndarray:
    """
    Return what *panel* shows of the recorded field *values*.

    That is *values* itself, or its ``derivative`` on the cell centres *coordinates*
    (:func:`gradient_magnitude`).

    Args:
        values: The recorded field.
        panel: The panel that selects the derivative.
        coordinates: The cell centres along each axis of *values*.

    Returns:
        The array to draw.
    """
    match panel.derivative:
        case None:
            return values
        case "gradient_magnitude":
            return gradient_magnitude(values, coordinates)


def field_panel_title(
    field: str | FieldPanel,
    channel: int = 0,
    *,
    catalog: VariableCatalog | None = None,
) -> str:
    """
    Return the title of a panel.

    A gradient panel gets the LaTeX of its gradient magnitude. A component of a vector field gets
    the LaTeX of its symbol and axis, such as ``$u_x$``. Any other field gets its name, capitalized,
    with spaces for underscores.

    Args:
        field: The field name or the panel.
        channel: The component of a vector field. A panel carries its own channel.
        catalog: The variable catalog that declares the components of an observable.

    Returns:
        The title.
    """
    panel = _coerce_panel(field, channel)
    if panel.derivative is not None:
        return _gradient_latex(panel.field)
    symbol = FIELD_SYMBOLS.get(panel.field)
    if symbol is not None and _is_vector_observable(panel.field, catalog):
        return _component_latex(symbol, panel.channel)
    return panel.field.replace("_", " ").capitalize()


def field_axis_label(
    field: str | FieldPanel,
    channel: int = 0,
    *,
    catalog: VariableCatalog | None = None,
) -> str:
    """
    Return the axis label of a panel.

    A gradient panel gets the LaTeX of its gradient. A field that has a symbol gets that symbol. A
    component beyond component 0 of a vector field also gets its axis subscript. Any other field
    gets its name.

    Args:
        field: The field name or the panel.
        channel: The component of a vector field. A panel carries its own channel.
        catalog: The variable catalog that declares the components of an observable.

    Returns:
        The label.
    """
    panel = _coerce_panel(field, channel)
    if panel.derivative is not None:
        return _gradient_latex(panel.field)
    symbol = FIELD_SYMBOLS.get(panel.field)
    if symbol is None:
        return panel.field
    if panel.channel and _is_vector_observable(panel.field, catalog):
        return _component_latex(symbol, panel.channel)
    return rf"${symbol}$"


def video_panel_label(panel: FieldPanel) -> str:
    """
    Return the label of a panel in the label bar of a video.

    The label is the title of the panel, or ``grad density`` for a gradient, because a bar is narrow.

    Args:
        panel: The panel to label.

    Returns:
        The label.
    """
    if panel.derivative is None:
        return field_panel_title(panel)
    return panel.name.replace("_", " ")
