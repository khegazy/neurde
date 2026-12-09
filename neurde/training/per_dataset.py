# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The validation results by dataset, for a run that trains on a mixture.

The validation loss of a mixture is one number: the pooled mean over the samples of
every case. It does not say which case the model learns worse. This module validates
each case on its own. The pool is their sample-weighted mean, which is the same value
from one pass over the data. The run reports both without validating twice. The reports
go to three places, so that many datasets do not swamp a console:

* The console gets one line of the loss. With few datasets (``LISTED``) the line names
  each one. Otherwise it gives the count, the minimum, the median and the maximum, and
  the datasets of the extremes.
* The tracker gets every metric of every dataset (``valid/<dataset>/<metric>``).
* A CSV in the ``results`` directory of the run gets every dataset at every validation,
  whatever the tracker is.

It is a separate file because ``validation.py`` computes the results and
``tracker_metrics.py`` reports them. Both need the same label prefix and layout.
"""

from __future__ import annotations

import csv
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

PREFIX = "valid/"
"""A result labelled ``valid/<dataset>`` is the validation on one case of a mixture."""

LISTED = 4
"""The console names each dataset up to this count and summarizes a larger mixture."""


def short_labels(labels: Sequence[str]) -> list[str]:
    """
    Drop the leading and trailing words that all labels share.

    The words are ``_``-separated. ``Re-50k_Ma-1en1_l-80_r0-1`` and
    ``Re-62p5k_Ma-1en1_l-80_r0-1`` become ``Re-50k`` and ``Re-62p5k``. If the result
    would name two datasets alike, the labels stay as they are.

    Args:
        labels: The dataset labels of a mixture.

    Returns:
        The shortened labels, in the same order.
    """
    if len(labels) < 2:
        return list(labels)
    words = [label.split("_") for label in labels]
    most = min(len(w) for w in words) - 1
    lead = 0
    while lead < most and len({w[lead] for w in words}) == 1:
        lead += 1
    trail = 0
    while trail < most - lead and len({w[-1 - trail] for w in words}) == 1:
        trail += 1
    short = ["_".join(w[lead : len(w) - trail]) for w in words]
    return short if len(set(short)) == len(short) else list(labels)


def pooled(
    by_dataset: Mapping[str, Mapping[str, np.ndarray]], samples: Mapping[str, int]
) -> dict[str, np.ndarray]:
    """
    Pool the metrics of the datasets, weighting each by its samples.

    Args:
        by_dataset: The metrics of each dataset, by dataset name and metric name. The
            first dataset supplies the metric names.
        samples: The number of samples of each dataset, by dataset name.

    Returns:
        The sample-weighted mean of each metric.
    """
    total = sum(samples.values())
    return {
        key: np.asarray(
            sum(samples[name] * values[key] for name, values in by_dataset.items())
            / total
        )
        for key in next(iter(by_dataset.values()))
    }


def loss_line(losses: Mapping[str, float]) -> str:
    """
    Return one console line of the loss of each dataset, or of their spread.

    Args:
        losses: The loss of each dataset, by dataset name.

    Returns:
        The loss of each dataset when there are at most ``LISTED``. Otherwise the count,
        the minimum, the median and the maximum, with the datasets of the extremes.
    """
    if len(losses) <= LISTED:
        return " | ".join(f"{name} {loss:.3e}" for name, loss in losses.items())
    lowest = min(losses, key=losses.__getitem__)
    highest = max(losses, key=losses.__getitem__)
    return (
        f"{len(losses)} datasets: min {losses[lowest]:.3e} ({lowest}) | median "
        f"{statistics.median(losses.values()):.3e} | max {losses[highest]:.3e} "
        f"({highest})"
    )


def append_rows(
    path: Path,
    step: int,
    results: Mapping[str, Mapping[str, np.ndarray]],
    samples: Mapping[str, int],
) -> None:
    """
    Append one row for each dataset to the CSV of the validation at a step.

    The function writes the header first when the file is missing or empty. The metric
    columns follow the sorted metric names, and each value has the format ``.8e``.

    Args:
        path: The CSV file. The function creates its directory if needed.
        step: The global step of the validation.
        results: The metrics of each dataset, by dataset name and metric name.
        samples: The number of samples of each dataset, by dataset name.
    """
    metrics = sorted(next(iter(results.values())))
    fresh = not path.is_file() or path.stat().st_size == 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if fresh:
            writer.writerow(["step", "dataset", "samples", *metrics])
        for name, values in results.items():
            writer.writerow(
                [step, name, samples[name], *(f"{values[key]:.8e}" for key in metrics)]
            )
