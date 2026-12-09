# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The domain-decomposition helpers of the continuum IBM: the halo width.

The functions give and check the halo width that a delta or MLS window needs on a
sharded axis. ``ibm.manager`` calls them in its setup. The multi-rank assembly is not
wired yet, so the file holds nothing about marker ownership.
"""

from __future__ import annotations

import math

from neurde.constants import MLS_KERNEL_SUPPORT_SLACK
from neurde.ibm.delta import (
    DeltaKernel,
    get_delta_kernel,
)
from neurde.runtime.distributed.layout import DomainDecomposition


def effective_ibm_window_kernel(
    kernel: DeltaKernel | str | None,
    *,
    transfer: str = "isotropic",
    mls_basis: str = "linear",
) -> DeltaKernel:
    """
    Return the kernel whose support sets the IBM window.

    A linear MLS basis needs a support of at least 2. A smaller kernel with
    ``transfer="onesided_mls"`` gives ``peskin_4``.

    Args:
        kernel: A delta kernel, its name, or ``None`` for the default kernel of
            ``get_delta_kernel``.
        transfer: The transfer mode of the obstacle. The comparison ignores case.
        mls_basis: The MLS basis of the obstacle. The comparison ignores case.

    Returns:
        The kernel that gives the support of the window.
    """
    k = get_delta_kernel(kernel)
    if (
        transfer.lower() == "onesided_mls"
        and mls_basis.lower() == "linear"
        and k.support < 2.0 - MLS_KERNEL_SUPPORT_SLACK
    ):
        return get_delta_kernel("peskin_4")
    return k


def required_continuum_ibm_halo(
    kernel: DeltaKernel | str | None,
    *,
    transfer: str = "isotropic",
    mls_basis: str = "linear",
) -> int:
    """
    Return the halo width that the delta or MLS window of a marker needs.

    Args:
        kernel: A delta kernel, its name, or ``None`` for the default kernel.
        transfer: The transfer mode of the obstacle.
        mls_basis: The MLS basis of the obstacle.

    Returns:
        The smallest halo width in cells for each sharded axis. The value is at least 1.
    """
    k = effective_ibm_window_kernel(kernel, transfer=transfer, mls_basis=mls_basis)
    return max(1, math.ceil(k.support - MLS_KERNEL_SUPPORT_SLACK))


def validate_continuum_ibm_halo_widths(
    domain_decomposition: DomainDecomposition | None, *, min_halo: int
) -> None:
    """
    Require a halo wide enough for the continuum IBM on every sharded axis.

    ``DomainDecomposition.require_halo`` raises a ``ValueError`` when a sharded axis has
    a narrower halo. Without a decomposition the function checks nothing.

    Args:
        domain_decomposition: The domain decomposition of the run, or ``None`` for none.
        min_halo: The smallest halo width in cells. ``required_continuum_ibm_halo``
            gives it.
    """
    if domain_decomposition is not None:
        domain_decomposition.require_halo(
            min_halo,
            subject="continuum IBM",
            reason=(
                "Need the full δ / MLS window in the padded brick for owned markers "
                "(see neurde.ibm.dd.required_continuum_ibm_halo)."
            ),
        )
