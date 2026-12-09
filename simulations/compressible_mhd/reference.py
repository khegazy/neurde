# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Sample the exact solution of the MHD wave and shock-tube cases on the mesh of a rollout.

The cases ``alfven_wave``, ``fast_wave`` and ``slow_wave`` state a wave in their
``initial_conditions`` (`MhdWaveIC`). The cases ``ryu_jones_2a`` and ``torrilhon_tube``
state two uniform states (`MhdShockTubeIC`). The file reads that block from the case file
of the current project, as the acoustic reference does. It scales the state as the
initializer does. It evaluates the exact solution at the time of the rollout with
:class:`~neurde.api.reference.MhdWave` for a wave and with
:func:`~neurde.api.reference.exact_mhd_riemann` for a tube. The state of a case and this
reference share the one formula.

The reference is that of the case file. A rollout records the group and the case id and
nothing else of its config, so an override of ``initial_conditions`` on the command line
does not reach the file: the overlay of such a run shows the solution of the file.
Evaluate `MhdWave` or `exact_mhd_riemann` directly to compare with an overridden state.
The tube has no boundary in the exact solution, so the overlay holds until a wave
reaches an end of the tube.

``neurde.reference.group`` loads ``simulations.compressible_mhd.reference`` and calls its
``sample_field`` for a rollout on two or more axes. The file is separate because the
loader looks for the mesh overlay of a group in this module and nowhere else.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import yaml
from neurde.api.config import Project
from neurde.api.reference import exact_mhd_riemann
from simulations.compressible_mhd.initialize import MhdShockTubeIC, MhdWaveIC
from torch import Tensor


def sample_field(
    coordinates: Sequence[Tensor],
    t: float,
    *,
    case_id: str,
    gamma: float,
    **kwargs: object,
) -> dict[str, Tensor] | None:
    """
    Sample the exact solution of a case on the mesh of a rollout.

    The box is the mesh: its corner is half a cell below the first centre, and its sides
    are the number of cells times the cell. The tube runs along the first axis.

    Args:
        coordinates: The cell centres along each axis, one 1-D tensor per axis, at least
            two cells long.
        t: The time of the sample, in the time units of the case. The cases are in lattice
            units, where a step is one unit.
        case_id: The id of the case.
        gamma: The ratio of specific heats.
        **kwargs: Extra keywords that the caller passes to every group. The function
            ignores them.

    Returns:
        ``density`` and ``pressure``, shaped like the mesh, and ``velocity`` and
        ``magnetic_field`` with a last axis of the components of the case: its
        ``physics.parameters.dimension`` or the number of axes. ``None`` when the case is
        neither a wave case nor a shock tube.
    """
    del kwargs
    path = Project.current().simulations / "compressible_mhd" / f"{case_id}.yaml"
    if not path.is_file():
        return None
    case = yaml.safe_load(path.read_text()) or {}
    block = case.get("initial_conditions")
    if not isinstance(block, dict):
        return None
    parameters = (case.get("physics") or {}).get("parameters") or {}
    components = max(int(parameters.get("dimension", 0)), len(coordinates))
    spacing = [float(x[1] - x[0]) for x in coordinates]
    lo = [float(x[0]) - h / 2.0 for x, h in zip(coordinates, spacing, strict=True)]
    length = [h * x.numel() for x, h in zip(coordinates, spacing, strict=True)]
    if "mode" in block:
        wave = MhdWaveIC.model_validate(block)
        fields = (
            wave.wave()
            .scaled(wave.cfl, gamma)
            .fields(coordinates, lo=lo, length=length, t=t, gamma=gamma)
        )
    elif "left" in block and "right" in block:
        tube = MhdShockTubeIC.model_validate(block)
        left, right, bx = tube.states(gamma)
        along = coordinates[0]
        first, second = (
            f * length[0] + lo[0] for f in (tube.interface, 1.0 - tube.interface)
        )
        in_second = along >= 0.5 * (first + second)
        # The second interface is the problem (left, right) and the first is the problem
        # (right, left). Each holds on its own half of the box until two waves meet,
        # in the middle of the band or at the edge of the box.
        pieces = []
        for outer, inner, x0, mask in (
            (right, left, first, ~in_second),
            (left, right, second, in_second),
        ):
            ray_t = t if t > 0.0 else 1.0
            positions = (
                along
                if t > 0.0
                else torch.where(along < x0, -1e30, 1e30).to(along.dtype)
            )
            solved = exact_mhd_riemann(outer, inner, bx, gamma, positions, x0, ray_t)
            assert solved is not None
            pieces.append((mask, solved))
        line = {
            name: torch.where(
                pieces[0][0].reshape(-1, *(1,) * (pieces[0][1][name].ndim - 1)),
                pieces[0][1][name],
                pieces[1][1][name],
            )
            for name in ("density", "pressure", "velocity", "magnetic_field")
        }
        rest = tuple(x.numel() for x in coordinates[1:])
        fields = {
            name: value.reshape(-1, *(1,) * len(rest), *value.shape[1:]).expand(
                -1, *rest, *value.shape[1:]
            )
            for name, value in line.items()
        }
    else:
        return None
    return {
        name: value[..., :components] if value.ndim > len(coordinates) else value
        for name, value in fields.items()
    }
