# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Verification report normalization (`neurde/verification/report.py`)."""

from __future__ import annotations

import json
from pathlib import Path

from neurde.verification.report import VerificationReport


def test_verification_report_from_mapping_promotes_unknown_keys_to_extra(
    tmp_path: Path,
) -> None:
    report = VerificationReport.from_mapping(
        {
            "case": "thermal_couette",
            "group": "ibm",
            "passed": True,
            "metrics": {"L2_u": 1.0e-3},
            "custom_note": "ok",
        }
    )

    written = json.loads(report.write_json(tmp_path / "report.json").read_text())

    assert report.case == "thermal_couette"
    assert report.passed is True
    assert report.metrics["L2_u"] == 1.0e-3
    assert report.extra["custom_note"] == "ok"
    assert written["extra"]["custom_note"] == "ok"
