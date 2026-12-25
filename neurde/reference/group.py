# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Discover and sample the analytic references of a group.

The rollout metadata writer and the rollout viewer import this module. It joins the
exact solutions of this package with the reference modules of the project. So `riemann`
and `vortex` do not import the project.

A group-local reference is the module ``simulations/<group>/reference.py``. Its contract
is::

    def sample(
        x: Tensor,
        t: float,
        *, case_id: str, gamma: float, **kwargs: object,
    ) -> dict[str, Tensor] | None:
        ...

``sample`` returns the primitive fields ``{density, velocity, pressure, ...}`` on the
mesh ``x`` at time ``t``. It returns ``None`` when that ``case_id`` has no closed-form
reference.

A case whose ``initial_conditions`` state a Riemann problem
(:class:`~neurde.config.components.riemann.RiemannIC`) needs no ``reference.py``. Its
reference is the exact solution of the problem that the case paints. If a group has
neither, it has no analytic overlay.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, Protocol, runtime_checkable

import torch
import yaml
from torch import Tensor

from neurde.config.common.units import UnitsConfig
from neurde.config.components.initial_conditions import InitialConditions
from neurde.config.components.riemann import RiemannIC
from neurde.config.components.vortex import IsentropicVortexIC
from neurde.config.project import Project, group_module_path, load_group_module
from neurde.context.units_resolution import resolve_units
from neurde.physics_schemes.common.thermodynamics import resolve_specific_gas_constant
from neurde.reference.riemann.euler_1d import exact_riemann
from neurde.reference.riemann.euler_nd import exact_riemann_field
from neurde.reference.vortex import isentropic_vortex

_log = logging.getLogger(__name__)


@runtime_checkable
class GroupReference(Protocol):
    """
    A group module with a ``sample`` function: the 1-D line overlay.

    `GroupFieldReference` is the N-D mesh overlay.
    """

    def sample(
        self,
        x: Tensor,
        t: float,
        *,
        case_id: str,
        gamma: float,
        **kwargs: object,
    ) -> dict[str, Tensor] | None:
        """
        Sample the primitive fields of a case on a line.

        Args:
            x: The cell-center positions along the line, a uniformly spaced 1-D tensor.
            t: The time, positive.
            case_id: The id of the case.
            gamma: The ratio of specific heats.
            **kwargs: The extra keywords that the caller passes on.

        Returns:
            The primitive fields on *x*, or ``None`` if the case has no closed-form
            reference.
        """
        ...


@runtime_checkable
class GroupFieldReference(Protocol):
    """
    A group module with a ``sample_field`` function: the N-D mesh overlay.

    `GroupReference` is the 1-D line overlay. See ``simulations/acoustic/reference.py``
    for an example.
    """

    def sample_field(
        self,
        coordinates: Sequence[Tensor],
        t: float,
        *,
        case_id: str,
        gamma: float,
        **kwargs: object,
    ) -> dict[str, Tensor] | None:
        """
        Sample the primitive fields of a case on a mesh of two or more axes.

        Args:
            coordinates: The cell-center coordinates along each axis, one 1-D tensor per
                axis.
            t: The time, positive.
            case_id: The id of the case.
            gamma: The ratio of specific heats.
            **kwargs: The extra keywords that the caller passes on.

        Returns:
            The primitive fields on the mesh, or ``None`` if the case has no closed-form
            reference.
        """
        ...


def _case_gas_constant(case: Mapping[str, Any]) -> float:
    """Resolve the specific gas constant of a case file, in the units of the case."""
    physics = case.get("physics")
    parameters = physics.get("parameters") if isinstance(physics, Mapping) else None
    parameters = parameters if isinstance(parameters, Mapping) else {}
    units = case.get("units")
    return resolve_specific_gas_constant(
        R_specific=parameters.get("R_specific"),
        molar_mass=parameters.get("molar_mass"),
        fluid=parameters.get("fluid"),
        units=resolve_units(
            UnitsConfig.model_validate(units) if isinstance(units, Mapping) else units
        ),
    )


@cache
def riemann_cases(group: str) -> dict[str, tuple[RiemannIC, float]]:
    """
    Find the Riemann cases of a group.

    A case file whose ``initial_conditions`` carry ``left`` and ``right`` states is a
    Riemann case. It must then validate as a :class:`RiemannIC`, so a typo is an error
    and not a missing overlay. An oblique or moving case has no overlay along ``x``. Its
    exact field is :func:`~neurde.reference.riemann.euler_nd.exact_riemann_field`. The
    gas constant is that of the case, in its units: the authored ``R_specific``, else
    the one of its ``molar_mass`` or ``fluid``, else that of air.

    Args:
        group: The group name, a directory under the simulations of the project.

    Returns:
        A dict from case id to the Riemann problem and the gas constant of the case.
        Oblique and moving cases are left out.
    """
    cases: dict[str, tuple[RiemannIC, float]] = {}
    for path in sorted((Project.current().simulations / group).glob("*.yaml")):
        case = yaml.safe_load(path.read_text())
        block = case.get("initial_conditions") if isinstance(case, dict) else None
        if not isinstance(block, dict) or not {"left", "right"} <= block.keys():
            continue
        ic = RiemannIC.model_validate(block)
        if not ic.on_the_first_axis:
            continue
        cases[str(case["id"])] = (ic, _case_gas_constant(case))
    return cases


def has_group_reference(group: str) -> bool:
    """
    Tell whether a group has an analytic reference.

    Args:
        group: The group name.

    Returns:
        ``True`` if the group has a ``reference.py`` or a Riemann case.
    """
    return group_module_path(group, "reference") is not None or bool(
        riemann_cases(group)
    )


def load_group_reference(group: str) -> GroupReference | None:
    """
    Load the reference module of a group.

    The function loads ``simulations.<group>.reference`` when the module exists. It
    prefers a normal import and falls back to a path load for namespace packages. A
    module whose ``sample`` is missing or not callable is ignored with a warning, unless
    it has a callable ``sample_field``: its group has only the N-D mesh overlay and no
    line overlay.

    Args:
        group: The group name.

    Returns:
        The module, or ``None`` if the group has no ``reference.py`` or the module has
        no callable ``sample``.
    """
    module = _load_group_module(group)
    if module is None:
        return None
    if not (isinstance(module, GroupReference) and callable(module.sample)):
        if load_group_field_reference(group) is None:
            _log.warning(
                "simulations.%s.reference has no callable sample(); ignoring", group
            )
        return None
    return module


def load_group_field_reference(group: str) -> GroupFieldReference | None:
    """
    Load the reference module of a group that has a ``sample_field``.

    ``sample_field`` is the N-D mesh overlay. `load_group_reference` loads the 1-D line
    one.

    Args:
        group: The group name.

    Returns:
        The module, or ``None`` if the group has no ``reference.py`` or the module has
        no callable ``sample_field``.
    """
    module = _load_group_module(group)
    if not (isinstance(module, GroupFieldReference) and callable(module.sample_field)):
        return None
    return module


def _load_group_module(group: str) -> object | None:
    """Load ``simulations.<group>.reference``, or return ``None`` without a file."""
    if not group or group_module_path(group, "reference") is None:
        return None
    mod_name = f"simulations.{group}.reference"
    try:
        return importlib.import_module(mod_name)
    except ImportError:
        return load_group_module(group, "reference")


def sample_group_reference(
    group: str,
    x: Tensor,
    t: float,
    *,
    case_id: str,
    gamma: float,
    **kwargs: object,
) -> dict[str, Tensor] | None:
    """
    Sample the analytic fields of a case of a group.

    The result is ``None`` if ``t <= 0`` or if the group has no ``reference.py``. It is
    also ``None`` if the ``case_id`` is unknown or the ``sample`` of the module returns
    ``None``. A Riemann case of the group takes the exact Riemann solution and needs no
    module.

    Args:
        group: The group name.
        x: The cell-center positions along the line, a uniformly spaced 1-D tensor.
        t: The time. A value of zero or less gives ``None``.
        case_id: The id of the case.
        gamma: The ratio of specific heats.
        **kwargs: The extra keywords that the caller passes to the ``sample`` of the
            module.

    Returns:
        The primitive fields on *x*, or ``None``.
    """
    if t <= 0.0:
        return None
    riemann = riemann_cases(group).get(case_id)
    if riemann is not None:
        ic, gas_constant = riemann
        spacing = (x[-1] - x[0]) / (x.numel() - 1)
        lo, length = float(x[0] - spacing / 2), float(spacing * x.numel())
        return exact_riemann(
            gamma=gamma,
            x=x,
            t=t,
            gas_constant=gas_constant,
            **ic.problem(gas_constant, x0=lo + ic.interface * length),
        )
    module = load_group_reference(group)
    if module is None:
        return None
    return module.sample(
        x,
        t,
        case_id=case_id,
        gamma=gamma,
        **kwargs,
    )


def sample_group_field_reference(
    group: str,
    coordinates: Sequence[Tensor],
    t: float,
    *,
    case_id: str,
    gamma: float,
    **kwargs: object,
) -> dict[str, Tensor] | None:
    """
    Sample an N-D analytic or semi-analytic reference of a case of a group.

    The result is ``None`` if ``t <= 0`` or if the group has no ``reference.py``. It is
    also ``None`` if the module has no ``sample_field`` or its ``sample_field`` returns
    ``None``. There is no free Riemann overlay here, because that of
    `sample_group_reference` is 1-D only. A group that wants one states its own
    ``sample_field``.

    Args:
        group: The group name.
        coordinates: The cell-center coordinates along each axis, one 1-D tensor per
            axis.
        t: The time. A value of zero or less gives ``None``.
        case_id: The id of the case.
        gamma: The ratio of specific heats.
        **kwargs: The extra keywords that the caller passes to the ``sample_field`` of
            the module.

    Returns:
        The primitive fields on the mesh, or ``None``.
    """
    if t <= 0.0:
        return None
    module = load_group_field_reference(group)
    if module is None:
        return None
    return module.sample_field(
        coordinates,
        t,
        case_id=case_id,
        gamma=gamma,
        **kwargs,
    )


@dataclass(frozen=True)
class MeshReference:
    """
    The exact primitives of a case on its mesh, and where they are the target.

    Args:
        fields: ``density`` and ``pressure``, shape ``(*spatial)``, and ``velocity``,
            shape ``(*spatial, dim)``.
        scored: A boolean array ``(*spatial)``. It marks the cells whose exact value the
            physics is held to.
    """

    fields: dict[str, Tensor]
    scored: Tensor


def exact_mesh_fields(
    ic: InitialConditions,
    *,
    gamma: float,
    gas_constant: float,
    coordinates: Sequence[Tensor],
    lo: Sequence[float],
    length: Sequence[float],
    t: float,
) -> MeshReference | None:
    """
    Compute the exact mesh solution of the problem that *ic* states.

    The solution is at time *t* at the cell centres of the mesh that the 1-D
    *coordinates* span. The function returns ``None`` for any initial condition other
    than an oblique or moving Riemann problem and the isentropic vortex. A Riemann
    problem that is oblique to the mesh or moving has the faces of its box open. The
    exact solution does not describe the cells that a disturbance from a face can reach
    in time *t*. ``scored`` leaves them out. The distance of the faces is the fastest
    signal speed of the exact solution times *t*. The vortex is periodic and scored
    everywhere.

    Args:
        ic: The ``initial_conditions`` of the case.
        gamma: The ratio of specific heats.
        gas_constant: The specific gas constant, which converts a stated temperature to
            a pressure.
        coordinates: The cell-center coordinates along each axis, one 1-D tensor per
            axis.
        lo: The lower corner of the domain, one value per axis.
        length: The extent of the domain along each axis.
        t: The time. Must be positive.

    Returns:
        The exact fields and the scored cells, or ``None`` when the initial condition
        has no exact mesh solution.
    """
    match ic:
        case RiemannIC() if not ic.on_the_first_axis:
            fields = exact_riemann_field(
                ic,
                gamma=gamma,
                gas_constant=gas_constant,
                coordinates=coordinates,
                lo=lo,
                length=length,
                t=t,
            )
            sound = torch.sqrt(gamma * fields["pressure"] / fields["density"])
            reach = float((fields["velocity"].norm(dim=-1) + sound).max()) * t
            mesh = torch.meshgrid(*coordinates, indexing="ij")
            scored = torch.ones_like(mesh[0], dtype=torch.bool)
            for axis, x in enumerate(mesh):
                scored &= (x - lo[axis] > reach) & (lo[axis] + length[axis] - x > reach)
            return MeshReference(fields=fields, scored=scored)
        case IsentropicVortexIC():
            fields = isentropic_vortex(
                ic, gamma=gamma, coordinates=coordinates, lo=lo, length=length, t=t
            )
            return MeshReference(
                fields=fields,
                scored=torch.ones_like(fields["density"], dtype=torch.bool),
            )
        case _:
            return None


def case_id_from_mapping(cfg: Mapping[str, Any] | None) -> str:
    """
    Read the case id from a configuration mapping.

    The id is the top-level ``id`` or the nested ``id`` of a mapping like
    ``save_config``.

    Args:
        cfg: The mapping, or ``None``.

    Returns:
        The id as a string, or ``default`` if the mapping has none.
    """
    if cfg is None:
        return "default"
    raw = cfg.get("id")
    if raw is not None and str(raw):
        return str(raw)
    case = cfg.get("simulation")
    if isinstance(case, Mapping):
        nested = case.get("id")
        if nested is not None and str(nested):
            return str(nested)
    return "default"


def group_from_mapping(cfg: Mapping[str, Any] | None) -> str:
    """
    Read the group name from a configuration mapping.

    The group is the top-level ``group`` or the nested ``group`` of a mapping like
    ``save_config`` or the attributes of a rollout. A ``case`` that is not a mapping
    counts as the group name.

    Args:
        cfg: The mapping, or ``None``.

    Returns:
        The group name, or an empty string if the mapping has none.
    """
    if cfg is None:
        return ""
    exp = cfg.get("group")
    if exp is not None and str(exp):
        return str(exp)
    case = cfg.get("simulation")
    if isinstance(case, Mapping):
        nested = case.get("group")
        if nested is not None and str(nested):
            return str(nested)
    if case is not None and not isinstance(case, Mapping) and str(case):
        return str(case)
    return ""
