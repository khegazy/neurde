# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The spatial part of an LBM step: streaming, which moves each population along its link.

The population moves to the neighbouring node or by an interpolated fractional shift
(:mod:`neurde.solver.lbm.stream.interpolation`). The package offers ``get_stream``, which
builds the stream module of a solver.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from neurde.config.components.solver import LBMSolverConfig

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.lattice import Lattice
    from neurde.solver.lbm.stream.fixed.standard import StandardStream


def get_stream(
    stream_config: LBMSolverConfig | None,
    lattice: Lattice,
    dist_labels: Sequence[str],
    numeric: Numeric,
    tensor_dist_labels: Mapping[str, int] | None = None,
) -> StandardStream:
    """
    Build a stream module from configuration.

    A physics whose populations are vectors, such as MHD's ``Gmag``, supplies
    *tensor_dist_labels*. When it is not empty, the function builds the vector-aware
    streaming operator in place of the scalar one.

    Args:
        stream_config: The stream settings. None builds the defaults of
            ``LBMSolverConfig``.
        lattice: The lattice whose links the populations move along.
        dist_labels: The labels of the populations to stream.
        numeric: The device and the precision of the run.
        tensor_dist_labels: The component count of each vector population, as
            ``{label: n_components}``. None or empty means every population is a scalar.

    Returns:
        A ``VectorStream`` when *tensor_dist_labels* is not empty, else a
        ``StandardStream``.
    """
    from neurde.solver.lbm.stream.fixed.standard import StandardStream
    from neurde.solver.lbm.stream.fixed.vector import VectorStream

    config = LBMSolverConfig() if stream_config is None else stream_config
    if tensor_dist_labels:
        return VectorStream(
            config=config,
            lattice=lattice,
            dist_labels=dist_labels,
            tensor_dist_labels=tensor_dist_labels,
            numeric=numeric,
        )
    return StandardStream(
        config=config,
        lattice=lattice,
        dist_labels=dist_labels,
        numeric=numeric,
    )
