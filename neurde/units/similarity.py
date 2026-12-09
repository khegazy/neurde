# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The dimensionless similarity groups Re, Ma, Pr, Kn, Fr and Pm.

The physics and the grid optimizers build these groups before any report exists, and
``scale_report.py`` and ``validation.py`` read them. So they are a file of their own and
not part of the report.

The groups are what a case states, what the grid derivation matches and what a run
reports [@Krueger2017, Ch. 7; @Latt2008, Sec. 1]. All fields are optional because
different physics state different ones. An isothermal fluid has no Prandtl number. A
shallow-water run has a Froude number instead of a Mach number.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class SimilarityParameters:
    """
    The similarity groups of a run, with ``None`` where the physics does not define one.

    Args:
        reynolds: Reynolds number.
        mach: Mach number.
        prandtl: Prandtl number.
        knudsen: Knudsen number. :meth:`stated` sets it to ``Ma / Re``.
        froude: Froude number. A shallow-water run states it instead of a Mach number.
        prandtl_magnetic: Magnetic Prandtl number ``Pm``.
    """

    reynolds: float | None = None
    mach: float | None = None
    prandtl: float | None = None
    knudsen: float | None = None
    froude: float | None = None
    prandtl_magnetic: float | None = None

    @classmethod
    def stated(
        cls,
        *,
        reynolds: float | Tensor | None = None,
        mach: float | Tensor | None = None,
        prandtl: float | Tensor | None = None,
        froude: float | Tensor | None = None,
    ) -> SimilarityParameters:
        """
        Collect the similarity groups a case states, with the Knudsen number they imply.

        The Knudsen number is ``Kn = Ma / Re`` ([@Krueger2017, Eq. 7.22], an
        order-of-magnitude relation). A group that the case does not state is ``None``.
        The Knudsen number is ``None`` unless the case states both ``Ma`` and a non-zero
        ``Re``.

        Args:
            reynolds: Reynolds number, or None.
            mach: Mach number, or None.
            prandtl: Prandtl number, or None.
            froude: Froude number, or None.

        Returns:
            The groups as floats.
        """
        stated = {
            name: None if value is None else float(value)
            for name, value in (
                ("reynolds", reynolds),
                ("mach", mach),
                ("prandtl", prandtl),
                ("froude", froude),
            )
        }
        ma, re = stated["mach"], stated["reynolds"]
        return cls(**stated, knudsen=ma / re if ma is not None and re else None)

    def as_dict(self) -> dict[str, float]:
        """
        Flatten the groups that are set, for metadata and W&B.

        Returns:
            The groups that are not ``None``, keyed by field name.
        """
        out: dict[str, float] = {}
        for name in (
            "reynolds",
            "mach",
            "prandtl",
            "knudsen",
            "froude",
            "prandtl_magnetic",
        ):
            value = getattr(self, name)
            if value is not None:
                out[name] = value
        return out


def reynolds_from_lattice(u_l: float, N_x: float, nu_l: float) -> float:
    """
    Compute the Reynolds number from lattice quantities, ``Re = u_l N_x / nu_l``.

    This is the master Reynolds invariant in lattice units. At startup it must equal the
    physical Re to a relative tolerance of about 1e-12. The validation Re round-trip
    check uses it ([@Krueger2017, Ch. 7], plan Eq. 8).

    Args:
        u_l: Lattice velocity, in cells per step.
        N_x: Cells across the length on which the Reynolds number is measured.
        nu_l: Lattice kinematic viscosity, in cells squared per step.

    Returns:
        The Reynolds number.
    """
    return u_l * N_x / nu_l
