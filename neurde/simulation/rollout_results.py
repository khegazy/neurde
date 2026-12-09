# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The helpers for what a rollout returns when it writes no file.

The solver rollouts and the evaluation context import them. They work on a ``Fields``
carrier and not on a recorder or a file, so they stay out of the IO packages.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from neurde.fields import Fields
from neurde.fields.constants import TIME_KEYS


def resolve_rollout_return_dists(
    recorded_dists: Mapping[str, torch.Tensor],
    fields: Fields,
    dist_labels: Sequence[str],
) -> dict[str, torch.Tensor]:
    """
    Return the merged rollout populations, falling back to the live ``fields.dists``.

    When ``save_results`` is false and ``record_forecast`` is off, no per-step merge
    runs. ``merge_save_results()`` then yields an empty dict, although the carrier still
    holds the final populations.

    Args:
        recorded_dists: The populations that the recorder merged, by label.
        fields: The carrier that holds the final populations.
        dist_labels: The labels to take from the carrier when the recorder has none.

    Returns:
        The recorded populations, or the carrier's populations for ``dist_labels``.
    """
    if recorded_dists:
        return dict(recorded_dists)
    return {lbl: fields.dists[lbl] for lbl in dist_labels if lbl in fields.dists}


def batched_clock(
    value: torch.Tensor | Sequence[float | int],
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Lay a recorded clock out as ``[B, 1, T]``.

    The clock has one entry per recorded step. It has a row of entries per sample
    (``[B, T]``) when the samples of the rollout started at different steps. A dataset's
    targets carry their clocks in this layout, so a forecast and its target share one
    time axis.

    Args:
        value: The clock, shape ``(T,)`` or ``(B, T)``.
        batch_size: The number of samples ``B``.
        device: The device of the result.

    Returns:
        The clock as a contiguous tensor of shape ``[B, 1, T]``.
    """
    clock = torch.as_tensor(value, device=device)
    if clock.ndim == 2:
        return clock.reshape(batch_size, 1, -1).contiguous()
    clock = clock.reshape(1, 1, -1)
    return clock.expand(batch_size, 1, clock.shape[-1]).contiguous()


def forecast_on(
    fields: Fields,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """
    Split the forecast that :func:`write_predictions_onto` installed on a carrier.

    The split is the one the recorder returns. The second part is one flat key-space of
    the tensors among the observables and the top-level mesoscopic variables. A predicted
    variable is found by name. The function reads what the recorder would have recorded.
    Live scratch that the rollout left on the carrier is not part of it.

    Args:
        fields: The carrier that holds the forecast.

    Returns:
        The populations by label, and the flat variables by name.
    """
    recorded = fields.for_recording()
    leaves = {**recorded.observables}
    leaves.update((k, v) for k, v in recorded.mesoscopic.items() if k != "dists")
    dists = recorded.mesoscopic.get("dists", {})
    assert isinstance(dists, dict)
    return (
        {k: v for k, v in dists.items() if isinstance(v, torch.Tensor)},
        {k: v for k, v in leaves.items() if isinstance(v, torch.Tensor)},
    )


def write_predictions_onto(
    fields: Fields,
    dists: Mapping[str, torch.Tensor],
    variables: Mapping[str, torch.Tensor],
) -> None:
    """
    Install the rollout's recorded forecast on a carrier, time axis included.

    Training and mid-train validation read predictions from the carrier that the model
    was called on. A rollout that records its forecast in memory leaves it there. The
    recorded clocks (``time``, ``time_index``, ``time_convection``) go on as
    ``[B, 1, T]`` tensors, like the targets', so every entry of the forecast shares one
    time axis. The step size ``dt`` keeps its value.

    Args:
        fields: The carrier that receives the forecast.
        dists: The recorded populations by label.
        variables: The recorded variables by name.
    """
    for name, value in dists.items():
        fields.dists[name] = value
    # The batch the clocks are laid out for: any recorded tensor has it on axis 0. A
    # surrogate that predicts no population has only observables to read it from.
    reference = next(
        iter(
            [
                *fields.dists.values(),
                *(v for k, v in variables.items() if k not in TIME_KEYS and k != "dt"),
            ]
        ),
        None,
    )
    for name, value in variables.items():
        if name == "dt":
            continue
        if name in TIME_KEYS:
            if reference is not None:
                fields.observables[name] = batched_clock(
                    value, batch_size=int(reference.shape[0]), device=reference.device
                )
        elif name in fields.mesoscopic:
            fields.mesoscopic[name] = value
        else:
            fields.observables[name] = value
