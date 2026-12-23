# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What the weights of a learned component need of the run that loads them.

A checkpoint holds parameters and buffers. Their shapes say the widths and the lattice.
They do not say the choices that leave no parameter behind. Those are an activation, a
renormalization, the transform of the front end and which features are read in which
order. A load under another choice runs and computes a different function. So each
checkpoint carries the *interface* of the component that wrote it. The interface is the
resolved config of the component and its lattice. It leaves out the settings that do not
change the function of the parameters, such as the iteration counts of a solver. A load
compares it with the interface of the loading component.

The store verifies the interface, and the learned components and the trainer build it.
The file is separate so that those callers share one definition of the interface.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from pydantic import BaseModel

from neurde.config.plain import to_plain_dict
from neurde.logging import NeurdeProcessLog
from neurde.utils.dict_utils import flatten_nested_dict
from neurde.utils.fs import PathLike

logger = NeurdeProcessLog(__name__)

INTERFACE_KEY = "interface"
"""Where a checkpoint stores its interface."""

OTHER_LATTICES_KEY = "other_lattices"
"""The interface key of the further lattices that one set of weights was trained on."""

type Interface = dict[str, Any]


class CheckpointInterfaceError(ValueError):
    """The error for a checkpoint of another interface than the loader's."""


def component_interface(
    model_config: BaseModel,
    lattice_config: BaseModel,
    *,
    name: str,
    exempt: Collection[str] = (),
) -> Interface:
    """
    Build the interface of a learned component.

    The name is part of the interface. A closure trained as ``G`` is not loaded as
    ``F``.

    Args:
        model_config: The resolved config of the component.
        lattice_config: The config of the lattice that the component runs on.
        name: The name of the component: the population label of a closure, or
            ``collision``.
        exempt: The dotted paths into the model config of the settings that do not
            change the function of the parameters. The interface leaves them out, so a
            checkpoint loads under another value of them.

    Returns:
        A dictionary with the keys ``component``, ``model`` and ``lattice``.
    """
    model = to_plain_dict(model_config)
    for path in exempt:
        *parents, leaf = path.split(".")
        node: Any = model
        for key in parents:
            node = node.get(key) if isinstance(node, dict) else None
        if isinstance(node, dict):
            node.pop(leaf, None)
    return {"component": name, "model": model, "lattice": to_plain_dict(lattice_config)}


def verify_interface(
    expected: Interface | None,
    checkpoint: Mapping[str, Any],
    *,
    source: PathLike,
) -> None:
    """
    Refuse a checkpoint when its component's interface is not the expected one.

    A checkpoint written before checkpoints carried an interface loads with a warning.
    Its architecture is not checked, and the parameter shapes are all that guard the
    load.

    Args:
        expected: The interface of the loading component. ``None`` skips the check.
        checkpoint: The loaded checkpoint, which holds its interface under
            ``interface``.
        source: The file or directory of the checkpoint, named in the messages.

    Raises:
        CheckpointInterfaceError: If the interface of the checkpoint differs from
            *expected*.
    """
    if expected is None:
        return
    stored = checkpoint.get(INTERFACE_KEY)
    if stored is None:
        logger.warning(
            "Checkpoint %s carries no interface: only the parameter shapes were "
            "checked, not its activation, renormalization or inputs.",
            source,
        )
        return
    stored, expected = dict(stored), dict(expected)
    expected.pop(OTHER_LATTICES_KEY, None)
    # Weights trained on several cases run on the lattice of any of them.
    if expected.get("lattice") in stored.pop(OTHER_LATTICES_KEY, []):
        expected["lattice"] = stored.get("lattice")
    a, b = flatten_nested_dict(stored), flatten_nested_dict(expected)
    differences = [
        f"  {path}: checkpoint {a.get(path)!r}, this run {b.get(path)!r}"
        for path in sorted(a.keys() | b.keys())
        if a.get(path) != b.get(path)
    ]
    if differences:
        raise CheckpointInterfaceError(
            f"{source} was written by a component of another interface than this "
            "run's:\n" + "\n".join(differences)
        )
