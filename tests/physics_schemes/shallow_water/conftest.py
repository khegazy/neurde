# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Shallow water on the finite-volume step is run on both of its transports."""

from __future__ import annotations

import pytest

TRANSPORTS = {
    "face_flux": (),
    "semi_lagrangian": (
        "~case.solver.transport",
        "++case.solver.transport={type: semi_lagrangian}",
    ),
}
"""The overrides that move a finite-volume case from the face-flux transport (the default) to the
semi-Lagrangian one."""


@pytest.fixture(params=TRANSPORTS, ids=list(TRANSPORTS))
def transport(request: pytest.FixtureRequest) -> tuple[str, ...]:
    """The overrides of the transport a test runs on."""
    return TRANSPORTS[request.param]
