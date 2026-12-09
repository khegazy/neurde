# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/io/rollout/read/bp.py`: pulling slabs out of an ADIOS2 step payload."""

from __future__ import annotations

import numpy as np
from neurde.io.rollout.read.bp import extract_slab_from_bp_payload


def test_extract_slab_from_bp_payload() -> None:
    payload = {
        "observables/density": np.full((1, 1, 4), 2.0),
        "observables/temperature": np.full((1, 1, 4), 0.5),
        "observables/pressure": np.full((1, 1, 4), 1.0),
        "observables/velocity": np.zeros((1, 2, 4)),
        "mesoscopic/stability_scale": np.full((1, 1, 4), 0.42),
    }
    payload["observables/velocity"][0, 1] = 3.0

    np.testing.assert_allclose(extract_slab_from_bp_payload(payload, "pressure"), 1.0)
    np.testing.assert_allclose(
        extract_slab_from_bp_payload(payload, "velocity", channel=1), 3.0
    )
    np.testing.assert_allclose(
        extract_slab_from_bp_payload(payload, "stability_scale", source="mesoscopic"),
        0.42,
    )
