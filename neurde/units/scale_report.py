# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
``ScaleReport``, the record of what the normalization of a run came out as.

The physics read the report in their startup checks, ``neurde.simulation`` builds it, and
``validation.py`` runs the checks on it. It is separate from ``conversion.py`` and
``similarity.py`` because it joins them with the grid and the lattice numbers of one
run.

The report serves the startup checks and the recorded ``normalization_plan`` attribute.
``build_context`` settles the scales, and the ``Units`` of the run holds them.
:attr:`ScaleReport.scales` is the same four-key dict and not a second derivation.

Two orthogonal axes describe the report (see the plan doc):

- ``discretization_mode`` is how the grid was obtained: ``given`` or ``optimal``.
- ``unit_system`` is the name of the unit system: ``SI``, ``CGS``, ``lattice``,
  ``custom`` or ``None``. ``lattice`` and ``None`` give identity-ish conversions, which
  are pure bookkeeping.

There are no frame-tagged tensor or scalar wrappers. The member that holds a value
(``physical`` is P, ``lattice`` is L) and the ``ConversionFactors`` between them
determine its frame.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from .conversion import ConversionFactors
from .similarity import SimilarityParameters

if TYPE_CHECKING:  # avoid an import cycle / hard dep at runtime
    from neurde.grid import SpatialGrid, TimeAxis


@dataclass(frozen=True)
class ScaleReport:
    """
    What the normalization of one run came out as.

    Args:
        physics_name: Name of the physics, or None.
        lattice_name: Name of the lattice, or None.
        discretization_mode: How the grid was obtained, ``"given"`` or ``"optimal"``.
        unit_system: Name of the unit system, or None.
        physical: The reference scales of the flow (density, temperature, length,
            velocity) as the case states them, in the case's units. It holds only those
            the case states.
        conversion: The conversion factors between the physical frame and the lattice
            frame.
        lattice: The lattice-frame numbers of the plan, keyed as the startup checks read
            them, for example ``u_l`` and ``nu_l``.
        similarity: The similarity groups of the run.
        scales: The resolved ``{mass, length, time, temperature}`` dict that this plan
            produces.
        density_reference: Reference density ``rho0_p``, in the physical density unit.
        pressure_policy: The recorded-pressure convention that the physics declares,
            back-filled once the physics exists. It is ``"absolute"``,
            ``"fluctuation_referenced"``, or None when the physics records no pressure
            observable (MHD, shallow water). None and not a default string, so that a
            reader can tell "the pressure of this file is absolute" from "this file has
            no pressure". The plan is built before the physics, so a default would claim
            what the plan cannot yet support.
        p_ref: Physical ambient pressure, or None when there is none.
        grid: The resolved grid that the scales were set on. The checks that read it
            keep it. The rollout file records the grid itself, so the plan does not
            serialize it.
        time: The resolved time axis that the scales were set on, kept for the same
            reason as ``grid``.
    """

    physics_name: str | None
    lattice_name: str | None
    discretization_mode: Literal["given", "optimal"]
    unit_system: str | None
    physical: dict[str, float]
    conversion: ConversionFactors
    lattice: dict[str, float]
    similarity: SimilarityParameters
    scales: dict[str, float]
    density_reference: float
    pressure_policy: str | None = None
    p_ref: float | None = None
    grid: SpatialGrid | None = field(default=None, repr=False)
    time: TimeAxis | None = field(default=None, repr=False)

    @classmethod
    def from_characteristic_scales(
        cls,
        *,
        characteristic_scales: dict[str, float],
        dim: int,
        unit_system: str | None,
        physics_name: str | None = None,
        lattice_name: str | None = None,
        grid: SpatialGrid | None = None,
        time: TimeAxis | None = None,
        discretization_mode: Literal["given", "optimal"] = "given",
        pressure_policy: str | None = None,
        p_ref: float | None = None,
        lattice: dict[str, float] | None = None,
        similarity: SimilarityParameters | None = None,
        physical: dict[str, float] | None = None,
    ) -> ScaleReport:
        """
        Build a plan from an already-resolved characteristic-scales dict.

        The method wraps the dict that the solver already computes and holds it
        unchanged as ``scales``. It derives the conversion factors from the scales:
        ``C_x = length``, ``C_t = time``, ``C_rho = mass / length**dim = rho0`` and
        ``C_T = temperature``. The density reference is ``mass / length**dim``.

        Args:
            characteristic_scales: The scales keyed ``mass``, ``length``, ``time`` and
                ``temperature``, in physical units.
            dim: The spatial dimension of the physics.
            unit_system: Name of the unit system, or None.
            physics_name: Name of the physics, or None.
            lattice_name: Name of the lattice, or None.
            grid: The resolved grid, or None.
            time: The resolved time axis, or None.
            discretization_mode: How the grid was obtained, ``"given"`` or
                ``"optimal"``.
            pressure_policy: The recorded-pressure convention of the physics, or None.
            p_ref: Physical ambient pressure, or None.
            lattice: The lattice-frame numbers of the plan. None gives an empty dict.
            similarity: The similarity groups of the run. None gives groups that are all
                ``None``.
            physical: The reference scales that the case states. None gives an empty
                dict.

        Returns:
            The plan.
        """
        cs = dict(characteristic_scales)
        density_reference = cs["mass"] / cs["length"] ** dim
        conversion = ConversionFactors.from_characteristic_scales(cs, dim)
        return cls(
            physics_name=physics_name,
            lattice_name=lattice_name,
            discretization_mode=discretization_mode,
            unit_system=unit_system,
            physical=dict(physical) if physical else {},
            conversion=conversion,
            lattice=dict(lattice) if lattice else {},
            similarity=similarity if similarity is not None else SimilarityParameters(),
            scales=cs,
            density_reference=density_reference,
            pressure_policy=pressure_policy,
            p_ref=p_ref,
            grid=grid,
            time=time,
        )

    # ---------------------------------- Serialization ------------------------ #

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize the plan to a JSON-safe dict.

        The dict has no ``discretization`` entry, because the rollout metadata persists
        it separately.

        Returns:
            The dict of the plan. The ``characteristic_scales`` entry holds ``scales``.
        """
        return {
            "physics_name": self.physics_name,
            "lattice_name": self.lattice_name,
            "dim": self.conversion.dim,
            "discretization_mode": self.discretization_mode,
            "unit_system": self.unit_system,
            "physical": dict(self.physical),
            "conversion": self.conversion.as_dict(),
            "lattice": dict(self.lattice),
            "similarity": self.similarity.as_dict(),
            "characteristic_scales": dict(self.scales),
            "density_reference": self.density_reference,
            "pressure_policy": self.pressure_policy,
            "p_ref": self.p_ref,
        }

    def to_json(self) -> str:
        """
        Serialize the plan to a JSON string.

        Returns:
            The JSON text of :meth:`to_dict`, with sorted keys.
        """
        return json.dumps(self.to_dict(), sort_keys=True)

    def tracker_scalars(self) -> dict[str, float]:
        """
        Flatten the plan to ``units/<name>`` scalars for an experiment tracker.

        The scalars are the conversion, similarity, lattice and reference fields of the
        plan. They are numeric only, so W&B and MLflow accept them
        (:class:`~neurde.logging.trackers.base.ExperimentTracker`).

        Returns:
            The scalars, keyed ``units/<name>``.
        """
        out: dict[str, float] = {}
        for key, value in self.conversion.as_dict().items():
            out[f"units/{key}"] = value
        for key, value in self.similarity.as_dict().items():
            out[f"units/{key}"] = value
        for key, value in self.lattice.items():
            out[f"units/{key}"] = value
        out["units/density_reference"] = self.density_reference
        if self.p_ref is not None:
            out["units/p_ref"] = self.p_ref
        return out
