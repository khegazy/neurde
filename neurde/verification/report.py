# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The structured, JSON-serializable report of a verification.

``VerificationReport`` holds the outcome of a ``verify_<case>`` hook after a protocol rollout.
It converts a hook's mapping to a report, writes the report as JSON and formats a summary.

The file is separate because ``neurde.verification.load``, ``neurde.verification.run`` and the
tests all import the report, and it depends on no solver code.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class VerificationReport:
    """
    The outcome of ``verify_<case>`` after a protocol rollout.

    Args:
        case: The case id.
        group: The group of the case, or ``None``.
        passed: Whether the case passes verification.
        metrics: The measured values by name.
        gates: The limit by name. A metric must stay at or below its limit.
        checks: The result of each named check.
        citation: The source of the reference result, or ``None``.
        protocol: The protocol of the run, or ``None``.
        steps: The number of steps of the rollout, or ``None``.
        seed_analytic: Whether the run seeded the analytic state, or ``None``.
        extra: Any other key that the hook returned.
    """

    case: str
    group: str | None
    passed: bool
    metrics: dict[str, Any] = field(default_factory=dict)
    gates: dict[str, float] = field(default_factory=dict)
    checks: dict[str, bool] = field(default_factory=dict)
    citation: str | None = None
    protocol: str | None = None
    steps: int | None = None
    seed_analytic: bool | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> VerificationReport:
        """
        Normalize a dict that a case hook returned into a report.

        Keys that the report does not name go to ``extra``. A missing ``passed`` counts as
        ``False``.

        Args:
            data: The dict that the hook returned.

        Returns:
            The report.
        """
        known = {
            "case",
            "group",
            "passed",
            "metrics",
            "gates",
            "checks",
            "citation",
            "protocol",
            "steps",
            "seed_analytic",
            "extra",
        }
        extra = dict(data.get("extra") or {})
        for key, value in data.items():
            if key not in known:
                extra[key] = value
        return cls(
            case=str(data.get("case") or ""),
            group=data.get("group"),
            passed=bool(data.get("passed", False)),
            metrics=dict(data.get("metrics") or {}),
            gates={k: float(v) for k, v in dict(data.get("gates") or {}).items()},
            checks={k: bool(v) for k, v in dict(data.get("checks") or {}).items()},
            citation=data.get("citation"),
            protocol=data.get("protocol"),
            steps=int(data["steps"]) if data.get("steps") is not None else None,
            seed_analytic=(
                bool(data["seed_analytic"])
                if data.get("seed_analytic") is not None
                else None
            ),
            extra=extra,
        )

    def to_dict(self) -> dict[str, Any]:
        """
        Return the report as a dict, without the optional entries that are empty.

        Returns:
            The dict. It omits ``extra``, ``citation``, ``protocol``, ``steps``,
            ``seed_analytic`` and ``group`` when they are empty or ``None``.
        """
        out = asdict(self)
        if not out["extra"]:
            del out["extra"]
        if out["citation"] is None:
            del out["citation"]
        if out["protocol"] is None:
            del out["protocol"]
        if out["steps"] is None:
            del out["steps"]
        if out["seed_analytic"] is None:
            del out["seed_analytic"]
        if out["group"] is None:
            del out["group"]
        return out

    def write_json(self, path: Path | str) -> Path:
        """
        Write the report as JSON, with sorted keys and an indent of 2.

        The method creates the parent directories of *path*.

        Args:
            path: The file to write.

        Returns:
            The path of the file as a ``Path``.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
        return path

    def summary_lines(self, *, device: str | None = None) -> list[str]:
        """
        Return a generic one-block summary of the report.

        A case hook can supply a richer formatter.

        Args:
            device: The device name to show, or ``None``.

        Returns:
            The lines of the summary.
        """
        exp = self.group or "?"
        lines = [
            f"=== {exp}/{self.case} verification ===",
            (
                f"device={device} steps={self.steps} "
                f"seed_analytic={self.seed_analytic} protocol={self.protocol}"
            ),
            f"passed={self.passed}",
        ]
        if self.checks:
            checks = "  ".join(
                f"{k}={'PASS' if v else 'FAIL'}" for k, v in sorted(self.checks.items())
            )
            lines.append(f"checks: {checks}")
        if self.metrics:
            metric_bits = []
            for key in sorted(self.metrics):
                val = self.metrics[key]
                if isinstance(val, float):
                    metric_bits.append(f"{key}={val:.4e}")
                elif val is not None:
                    metric_bits.append(f"{key}={val}")
            if metric_bits:
                lines.append("metrics: " + "  ".join(metric_bits))
        if self.gates:
            gate_bits = "  ".join(f"{k}≤{v:.4e}" for k, v in sorted(self.gates.items()))
            lines.append(f"gates: {gate_bits}")
        if self.citation:
            lines.append(f"citation: {self.citation}")
        return lines
