# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The simulation of a run that names its datasets (``data=[...]``).

A dataset records the simulation that made it (``config.yaml``). A run that reads data
takes that record and does not compose it again from ``simulations/``. So the two
cannot drift apart. ``compose.py`` calls :func:`apply_recorded_case` before its other
steps. It is a separate file because it reads the data directories, which no other
compose step does.
"""

from __future__ import annotations

import re
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import MappingProxyType
from typing import Any

from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict

from neurde.config.simulation_models import SIMULATION_KEYS
from neurde.config.task_models import DATA_TASKS, TRAIN_TASKS
from neurde.io.dataset.index import CONFIG_FILENAME
from neurde.io.dataset.manifest import simulation_complete
from neurde.utils.fs import as_path

NO_CASE_FILE = "no_case_file"
"""The key under ``case`` by which ``overrides.py`` says it composed no case file."""

_IDENTITY_KEY = re.compile(r"[0-9a-f]{8}")

_PLANNED: ContextVar[Mapping[str, Mapping[str, Any]]] = ContextVar(
    "planned_datasets", default=MappingProxyType({})
)


@contextmanager
def planned_datasets(records: Mapping[str, Mapping[str, Any]]) -> Generator[None]:
    """
    Let a compose read datasets that are planned and not yet simulated.

    A grid planner checks a training run before the run that writes its data. Inside the
    block, a dataset of ``records`` is read from there, not from disk.

    Args:
        records: What each planned run will record in ``config.yaml``, keyed by its
            ``<group>/<case>/<identity key>``.

    Yields:
        Nothing.
    """
    token = _PLANNED.set(records)
    try:
        yield
    finally:
        _PLANNED.reset(token)


def case_of_entry(entry: str) -> str:
    """
    Give the ``<group>/<case>`` that an entry of ``data`` names.

    Args:
        entry: ``<group>/<case>``, or ``<group>/<case>/<identity key>``.

    Returns:
        The entry without its identity key.
    """
    head, _, last = entry.rpartition("/")
    return head if "/" in head and _IDENTITY_KEY.fullmatch(last) else entry


def recorded_directory(data_root: Path, entry: str) -> Path:
    """
    Find the dataset that an entry of ``data`` names.

    Args:
        data_root: The root of the datasets.
        entry: A dataset directory below the root, or a ``<group>/<case>`` that holds
            one complete dataset.

    Returns:
        The dataset directory.

    Raises:
        ValueError: If the entry names no dataset, or a case with several.
    """
    named = data_root / entry
    planned = [s for s in _PLANNED.get() if f"{s}/".startswith(f"{entry}/")]
    if len(planned) == 1:
        return data_root / planned[0]
    if (named / CONFIG_FILENAME).is_file():
        return named
    found = sorted(
        path.parent
        for path in named.glob(f"*/{CONFIG_FILENAME}")
        if simulation_complete(path.parent)
    )
    if len(found) == 1:
        return found[0]
    if not found:
        raise ValueError(
            f"data names {entry!r}, and {named} holds no complete dataset: simulate "
            "it first or set paths.data_root"
        )
    listed = ", ".join(f"{entry}/{path.name}" for path in found)
    raise ValueError(f"data names {entry!r}, which holds several datasets: {listed}")


def _forget_derived_lengths(recorded: DictConfig, typed: dict[Any, Any]) -> None:
    """
    Drop the recorded length of an axis whose cells or cell size the run typed.

    A record states all of ``grid``, ``resolution`` and ``length``, and the three must
    agree. A case file states two, and the length follows.
    """
    for axis, changes in (typed.get("discretization") or {}).items():
        if {"grid", "resolution"} & changes.keys() and "length" not in changes:
            with open_dict(recorded):
                recorded.discretization[axis].pop("length", None)


def _apply_to_lists(recorded: DictConfig, typed: dict[Any, Any]) -> None:
    """
    Apply what the run typed where the record holds a list and ``typed`` a mapping.

    ``OmegaConf.merge`` refuses that pair. With no case file, Hydra composes
    ``obstacles.0.radius=8`` as ``{0: {radius: 8}}``, which changes one item of the
    list. A record also states a position as ``[x, y]``, and a typed
    ``center.cell=[i, j]`` takes the place of the whole list.

    Args:
        recorded: The recorded block, which the function updates in place.
        typed: What the run typed under the same key. The function removes what it
            applied, so that the merge sees only the rest.
    """
    for key, value in list(typed.items()):
        if not isinstance(value, dict) or key not in recorded:
            continue
        node = recorded._get_node(key)
        if isinstance(node, DictConfig):
            _apply_to_lists(node, value)
        elif isinstance(node, ListConfig):
            if not all(str(index).isdigit() for index in value):
                del recorded[key]
                continue
            for index, change in value.items():
                item = node._get_node(int(index))
                if isinstance(item, DictConfig) and isinstance(change, dict):
                    _apply_to_lists(item, change)
                    change = OmegaConf.merge(item, change)
                node[int(index)] = change
            del typed[key]


def apply_recorded_case(cfg: DictConfig) -> None:
    """
    Take the simulation of a run from the record of its first dataset.

    What the run typed goes on top of the record. The step changes nothing for a
    task that reads no dataset. A synthetic stream has no dataset, so its
    run keeps its case file.

    Args:
        cfg: The composed root config, which the function updates in place.

    Raises:
        ValueError: If the run names no dataset or chose a simulation file, or an entry
            of ``data`` names no dataset or several.
    """
    no_case_file = NO_CASE_FILE in cfg
    changes = list(cfg[NO_CASE_FILE]) if no_case_file else []
    if no_case_file:
        with open_dict(cfg):
            del cfg[NO_CASE_FILE]
    composed = OmegaConf.to_container(cfg, resolve=False)
    assert isinstance(composed, dict)
    typed = {str(k): v for k, v in composed.items() if k in SIMULATION_KEYS}
    if typed.get("data_tier") is None:
        typed.pop("data_tier", None)
    if cfg.task.name not in DATA_TASKS or typed.get("simulation_subdir"):
        # A config that already holds its record passes through, as on a resume.
        return
    stage = "train" if cfg.task.name in TRAIN_TASKS else "eval"
    dataset = OmegaConf.select(cfg, f"task.{stage}.dataset")
    if dataset is not None and dataset.get("data_type") == "synthetic_equilibrium":
        if no_case_file:
            raise ValueError("a synthetic stream has no dataset: it takes sim=")
        return
    if typed.keys() - {"data_tier"} and not no_case_file:
        raise ValueError(
            f"{cfg.task.name} takes no sim=: name its datasets (data=[group/case]), "
            "which record their case. To change one value, set <key>=<value>"
        )
    data = cfg.get("data")
    if not data:
        raise ValueError(f"{cfg.task.name} needs data=[group/case]")
    data_root = as_path(cfg.paths.data_root).resolve()
    directory = recorded_directory(data_root, str(data[0]))
    planned = _PLANNED.get().get(directory.relative_to(data_root).as_posix())
    if planned is None:
        recorded = OmegaConf.load(directory / CONFIG_FILENAME).simulation
    else:
        recorded = OmegaConf.create(planned["simulation"])
    # The group and id that name the run come from the entry, not from the command line.
    typed.pop("group", None)
    typed.pop("id", None)
    _forget_derived_lengths(recorded, typed)
    # The record holds the grid that was derived, so nothing is left to derive.
    if "discretization" in recorded:
        recorded.discretization.pop("optimal", None)
    with open_dict(cfg):
        replaced = {change[1:] for change in changes if change.startswith("+")}
        # A whole block of another type or method also replaces the recorded one.
        for name, block in typed.items():
            if isinstance(block, dict) and "type" in block:
                for key in {"type", "method"} & block.keys():
                    was = OmegaConf.select(recorded, f"{name}.{key}")
                    if was not in (None, block[key]):
                        replaced.add(name)
        for name in replaced & set(recorded.keys()):
            del recorded[name]
        _apply_to_lists(recorded, typed)
        case = OmegaConf.merge(recorded, typed)
        assert isinstance(case, DictConfig)
        for path in (change[1:] for change in changes if change.startswith("-")):
            parent, _, name = path.rpartition(".")
            block = OmegaConf.select(case, parent) if parent else case
            if block is not None and name in block:
                del block[name]
            elif path.partition(".")[0] not in replaced:
                raise ValueError(f"~{path}: the recorded case has no such key")
        case.simulation_subdir = directory.relative_to(data_root).as_posix()
        for key in case:
            cfg[key] = case._get_node(key)


__all__ = [
    "NO_CASE_FILE",
    "apply_recorded_case",
    "case_of_entry",
    "planned_datasets",
    "recorded_directory",
]
