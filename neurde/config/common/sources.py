# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define MultipoleSourceConfig, the multipole sources that a case authors.

A source is a monopole, a dipole or a quadrupole of a given amplitude, position and
width. ``AMPLITUDE_QUANTITIES`` names the unit-table quantity of each amplitude.

``neurde.forcing.laws.multipole`` and ``components.forcing`` import the schema. It sits
in the config layer, so the forcing law and the ``forcing:`` block share it.

References:
    - [@Xiao2025]: the multipole source terms.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from neurde.config.components.runtime_control import TrackConfig, TrackReference

MultipoleSourceType = Literal[
    "monopole",
    "dipole",
    "longitudinal_quadrupole",
    "lateral_quadrupole",
]


AMPLITUDE_QUANTITIES: dict[MultipoleSourceType, str] = {
    "monopole": "q",
    "dipole": "F_src",
    "longitudinal_quadrupole": "B_src",
    "lateral_quadrupole": "b_src",
}
"""
The unit-table name of a source's ``amplitude``, by type.

The amplitude is a mass-density rate, a force density or a stress.
``MultipoleSourceTarget.unit_dimensions`` declares them.
"""


class MultipoleSourceConfig(BaseModel):
    """
    One multipole source: a mass source, a force or a quadrupole stress.

    Every number is in the units of the case. ``amplitude`` is a mass-density rate, a
    force density or a stress, by type. ``position`` is a length. ``width`` is the
    half-width of the Gaussian profile, a length.

    What moves in time is not on the source. It is driven, as the motion of an obstacle
    is. A source that runtime control drives names itself with ``control_id`` and states
    what moves it in ``drive``.

    Each entry of ``drive`` is a track, authored in the units of the case on the clock
    of the case. ``gain`` is a dimensionless factor of time that multiplies the
    amplitude. It is a waveform such as ``sinusoid`` or ``ricker``. A source without one
    is steady, with gain 1.

    ``angle``, in radians, gives the direction ``(cos, sin)`` of a dipole or quadrupole
    in place of ``direction``. ``position`` in ``drive`` gives where the source sits in
    place of the field. It is a length, a vector or one ``position.x``-style component.
    """

    model_config = ConfigDict(extra="forbid")

    # The multipole kind. It sets what ``amplitude`` measures.
    type: MultipoleSourceType
    # One coordinate for each axis, a length.
    position: list[float]
    # The strength, in the units of the case: a mass-density rate, a force density or a
    # stress, by ``type``.
    amplitude: float
    # The half-width of the Gaussian profile, a length.
    width: float
    # The unit vector of a dipole or quadrupole.
    direction: list[float] | None = None
    # The name by which runtime control finds a driven source.
    control_id: str | None = None
    # The tracks that move the source, by what they move
    # (``gain``, ``angle``, ``position``).
    drive: dict[str, TrackConfig | TrackReference] | None = None

    @property
    def amplitude_quantity(self) -> str:
        """The unit-table name of the ``amplitude``, set by the type of the source."""
        return AMPLITUDE_QUANTITIES[self.type]

    def scaled(
        self, *, amplitude: float, position: float, width: float
    ) -> MultipoleSourceConfig:
        """
        Return this source measured in other units.

        Only what carries units changes. The direction is a unit vector. The waveform,
        rotation and motion are tracks in the units of the case, so they stay.

        Args:
            amplitude: The factor that the unit table declares for the amplitude. The
                new amplitude is the old one divided by it.
            position: The factor that the unit table declares for a position. Each
                coordinate is divided by it.
            width: The factor that the unit table declares for the width. The new width
                is the old one divided by it.

        Returns:
            A copy of the source with the amplitude, the position and the width
            rescaled.
        """
        return self.model_copy(
            update={
                "amplitude": self.amplitude / amplitude,
                "position": [x / position for x in self.position],
                "width": self.width / width,
            }
        )
