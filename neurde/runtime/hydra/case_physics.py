# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``apply_case_physics`` step, which settles what a case states at compose time.

The case is the one home of the physics it authors. Two facts cannot be read off the
YAML as written. They are the solver, where a surrogate gets its architecture folded in,
and an authored ``convection_velocity`` selector, which becomes the number the physics
uses.

This file is separate from ``compose.py``, its only importer, so the compose spine stays
a list of finalize steps, each in its own file.
"""

from __future__ import annotations

from typing import Any

from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict

from neurde.config.components.surrogate import (
    SURROGATE_MODEL_CONFIGS,
    NetworkSurrogateModelConfig,
)
from neurde.config.plain import to_plain_dict, to_plain_value
from neurde.config.plugins import load_external_plugins


def _lattice_q_from_compose(cfg: DictConfig) -> int | None:
    """The velocity-set size for surrogate channel counting, or ``None`` if unknown."""
    lattice_block = OmegaConf.select(cfg, "case.lattice")
    if lattice_block is None:
        return None
    if isinstance(lattice_block, (DictConfig, ListConfig)):
        lattice_plain = OmegaConf.to_container(lattice_block, resolve=True)
    else:
        lattice_plain = dict(lattice_block)
    if not isinstance(lattice_plain, dict):
        return None
    import torch

    from neurde.config.common.lattice import LatticeConfig
    from neurde.context.numeric import Numeric
    from neurde.lattice import get_lattice
    from neurde.logging import NeurdeProcessLog

    lattice = get_lattice(
        LatticeConfig.model_validate(lattice_plain),
        Numeric(dtype=torch.float64, device=torch.device("cpu")),
        logger=NeurdeProcessLog.null("neurde.compose.lattice_q"),
    )
    return lattice.Q


def _merge_surrogate_model_into_solver(cfg: DictConfig, solver: dict[str, Any]) -> None:
    """
    Fold the root ``surrogate`` preset into ``solver.model``.

    The function adds what only the case states: the spatial rank, the velocity-set size
    and the width of the network's input.

    Args:
        cfg: The composed root config.
        solver: The plain ``case.solver`` mapping, which the function updates in place.

    Raises:
        ValueError: If a ``surrogate`` preset is set and ``solver.type`` is not
            ``surrogate``.
    """
    task_name = OmegaConf.select(cfg, "task.name")
    surrogate = OmegaConf.select(cfg, "surrogate")
    if surrogate is None and task_name == "train_surrogate":
        surrogate = OmegaConf.create({"type": "fno"})
    if surrogate is None:
        return
    if solver.get("type") != "surrogate":
        raise ValueError(
            "surrogate config group requires solver.type=surrogate; "
            f"got solver.type={solver.get('type')!r}"
        )
    model = to_plain_dict(surrogate)
    model_type = str(model.setdefault("type", "fno"))
    spatial_grid = OmegaConf.select(cfg, "case.discretization.spatial.grid")
    n_dim = len(spatial_grid) if OmegaConf.is_list(spatial_grid) else 1
    model.setdefault("n_dim", n_dim)
    lattice_q = _lattice_q_from_compose(cfg)
    if model_type not in SURROGATE_MODEL_CONFIGS.models:
        load_external_plugins()
    config_cls = SURROGATE_MODEL_CONFIGS.models.get(model_type)
    if (
        lattice_q is not None
        and config_cls is not None
        and issubclass(config_cls, NetworkSurrogateModelConfig)
    ):
        model.setdefault("lattice_q", lattice_q)

    from neurde.fields.variables.spec import observable_label_channels
    from neurde.physics_schemes.registry import (
        get_physics_core_observables,
        get_physics_variables,
    )

    physics_type = OmegaConf.select(cfg, "case.physics.type")
    declared = get_physics_variables(physics_type, n_dim)

    def observable_channels(names: list[str]) -> int:
        return sum(
            observable_label_channels(name, spatial_dim=n_dim, declared=declared)
            for name in names
        )

    if model.get("channels") is None:
        dists, observables = list(model.get("dists") or []), model.get("observables")
        q = int(model.get("lattice_q") or lattice_q or 9)
        populations = sum(
            q if name in {"F", "G", "H", "Heq"} or name.endswith("eq") else 0
            for name in dists
        )
        width = populations + observable_channels(list(observables or []))
        if width > 0:
            model["channels"] = int(model.get("history") or 1) * width
    if model.get("observables") is None:
        output = OmegaConf.select(
            cfg, "case.physics.output_variables"
        ) or get_physics_core_observables(physics_type, n_dim)
        if output:
            model.setdefault("output_variables", list(output))
            model["observables"] = list(output)
            if model.get("channels") is None:
                model["channels"] = int(
                    model.get("history") or 1
                ) * observable_channels(list(output))
    solver["model"] = {**(solver.get("model") or {}), **model}


def apply_case_physics(cfg: DictConfig) -> None:
    """
    Settle ``case.solver`` and the convection selector of ``case.physics`` on the case.

    A solver block that states no ``type`` is an LBM one, as a case with no block is. The
    block can come from a case that states a setting without selecting a solver, or from
    ``solver.interpolation.degree=3`` on the command line. A surrogate gets its
    architecture folded into ``case.solver``. The task ``train_surrogate`` needs a
    surrogate solver, and a case cannot select one by
    accident. So the function refuses the task here and not at build time.

    An authored ``convection_velocity`` selector names a case initial-condition or
    boundary value. A physics is never handed such a value, so the function replaces the
    selector by its number. A selector that is already resolved, in a later finalize
    pass, stays as it is.

    Args:
        cfg: The composed root config. The function updates its ``case`` in place.

    Raises:
        ValueError: If the task is ``train_surrogate`` and ``case.solver.type`` is not
            ``surrogate``.
    """
    from neurde.units.convection import resolve_physics_convection_velocity_at_compose

    case = cfg.case
    solver = to_plain_dict(OmegaConf.select(case, "solver"))
    if solver:
        solver.setdefault("type", "lbm")
    if OmegaConf.select(cfg, "task.name") == "train_surrogate" and (
        solver.get("type") != "surrogate"
    ):
        raise ValueError(
            "task=train_surrogate requires solver.type=surrogate (e.g. solver=surrogate)"
        )
    _merge_surrogate_model_into_solver(cfg, solver)

    physics = to_plain_dict(case.physics)
    ic = OmegaConf.select(case, "initial_conditions")
    bc = OmegaConf.select(case, "boundary_conditions")
    ic_plain = to_plain_value(ic)
    bc_plain = to_plain_value(bc)
    resolve_physics_convection_velocity_at_compose(
        physics,
        case_initial_conditions=ic_plain if isinstance(ic_plain, dict) else None,
        boundary_conditions=bc_plain if isinstance(bc_plain, dict) else None,
    )
    with open_dict(case):
        if solver:
            case.solver = OmegaConf.create(solver)
        case.physics = OmegaConf.create(physics)
