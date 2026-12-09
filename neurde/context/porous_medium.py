# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The reader that builds the porosity of a case.

`build_porous_medium` makes the `PorousMedium` that `SpatialGrid.porous_medium` holds
(`neurde.grid.porous_medium`). The porosity has its own reader, a uniform value or a
rollout file. The reader is in this package and not beside the class because it reads a
rollout file (`neurde.io`) and takes a `Numeric`. Both sit above the grid, which holds
only the result. `build_context` calls it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from neurde.config.components.porous_medium import PorousMediumConfig
from neurde.grid.porous_medium import PorousMedium
from neurde.io.rollout.read.grouped import GroupedRolloutReader

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.runtime.distributed.layout import DomainDecomposition


def build_porous_medium(
    config: PorousMediumConfig, *, layout: DomainDecomposition, numeric: Numeric
) -> PorousMedium:
    """
    Build the medium a case states, cut to this rank's brick of a decomposed grid.

    A uniform value fills the brick. A file gives the field at its first recorded time.
    The file's grid must be the case's grid. A missing file, a missing observable, a file
    with no recorded time or a value outside ``[0, 1]`` raises an error.

    Args:
        config: The case's porous medium block, with a uniform ``value`` or a ``path`` to
            a rollout file and the ``observable`` to read.
        layout: This rank's view of the grid.
        numeric: The device and precision of the porosity tensor.

    Returns:
        The medium.

    Raises:
        ValueError: If the field of the file does not have the shape of the case's
            global grid.
    """
    if config.path is None:
        assert config.value is not None
        field = np.full(tuple(layout.local_grid), config.value)
    else:
        global_field = _read_porosity(config)
        if global_field.shape != tuple(layout.global_grid):
            raise ValueError(
                f"the porosity {config.observable!r} of {config.path} has shape "
                f"{global_field.shape}, not the case's grid "
                f"{tuple(layout.global_grid)}; coarse-grain the file to the grid first"
            )
        field = global_field[layout.spatial_slice]
    return PorousMedium(
        numeric.tensor(torch.as_tensor(field)).reshape(1, 1, *field.shape)
    )


def _read_porosity(config: PorousMediumConfig) -> np.ndarray:
    """
    Read the field at the first recorded time, finite and in ``[0, 1]``.

    Returns:
        The porosity field of the file's grid.

    Raises:
        FileNotFoundError: If the file does not exist.
        KeyError: If the file records no such observable.
        ValueError: If the file records no time, or the field is not finite or lies
            outside ``[0, 1]``.
    """
    path = config.path
    assert path is not None
    if not path.expanduser().exists():
        raise FileNotFoundError(f"the porous medium's file does not exist: {path}")
    with GroupedRolloutReader.open(path.expanduser()) as reader:
        meta = reader.meta()
        if not meta.has(config.observable):
            raise KeyError(
                f"{path} records no observable {config.observable!r} "
                f"(it has {list(meta.fields())})"
            )
        slots = reader.recorded_slots()
        if not len(slots):
            raise ValueError(f"{path} records no time")
        field = reader.read_slab(config.observable, int(slots[0]))
    if not np.isfinite(field).all() or field.min() < 0.0 or field.max() > 1.0:
        raise ValueError(
            f"the porosity {config.observable!r} of {path} must be a fluid fraction in "
            f"[0, 1] everywhere (it spans {np.nanmin(field):g} to {np.nanmax(field):g})"
        )
    return field
