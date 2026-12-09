# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The lattice that a grouped simulate rollout records, and the readers of that record.

`lattice_rollout_attrs` builds the lattice attributes of a file. The other functions
read them back. `run_attributes.py` calls the builder and `read/grouped.py` calls the
readers. Both backends share it, so HDF5 attrs and ADIOS2 attributes hold the same
record.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from neurde.io.rollout.scan import attr_as_str

if TYPE_CHECKING:
    from neurde.lattice import Lattice

LATTICE_ATTR = "lattice"
REFERENCE_SOUND_SPEED_ATTR = "reference_sound_speed"
REFERENCE_TEMPERATURE_ATTR = "reference_temperature"


def lattice_rollout_attrs(lattice: Lattice | None) -> dict[str, str | float]:
    """
    Build the lattice attributes of a grouped rollout, for HDF5 or ADIOS2.

    The result is empty when the run has no velocity set. This is the case for a learned
    surrogate. It predicts the macroscopic state directly, so there is no lattice to
    describe. A file written without these attributes is not a simulation source, and
    the readers say so by name. That is the honest answer. The alternative is to stamp a
    velocity set that nothing stepped on.

    Args:
        lattice: The lattice of the run, or `None`.

    Returns:
        The attributes. ``lattice`` is JSON with ``type``, ``shifts`` and
        ``use_static_weights``. ``reference_sound_speed`` and ``reference_temperature``
        are numbers.
    """
    if lattice is None:
        return {}
    shifts = lattice.shifts.detach().cpu().reshape(-1).tolist()
    config = {
        "type": lattice.name,
        "shifts": [float(x) for x in shifts],
        "use_static_weights": lattice.use_static_weights,
    }
    return {
        LATTICE_ATTR: json.dumps(config),
        REFERENCE_SOUND_SPEED_ATTR: lattice.reference_sound_speed,
        REFERENCE_TEMPERATURE_ATTR: lattice.reference_temperature,
    }


def reference_sound_speed_from_attrs(attrs: Mapping[str, Any]) -> float:
    """
    Read the geometric lattice sound speed that the simulate step stamped.

    The attribute is required. A rollout without it is rejected.

    Args:
        attrs: The attributes of the file.

    Returns:
        The geometric lattice sound speed.

    Raises:
        KeyError: If the attribute is missing, empty or undecodable.
    """
    raw = attrs.get(REFERENCE_SOUND_SPEED_ATTR)
    if raw is None:
        raise KeyError(
            f"Rollout is missing required attr {REFERENCE_SOUND_SPEED_ATTR!r}. "
            "A rollout written by a learned surrogate carries no lattice "
            "metadata, because a surrogate has no velocity set; anything else "
            "predates the attr and needs re-simulating with a current build."
        )
    text = attr_as_str(raw)
    if text is None:
        raise KeyError(
            f"Rollout attr {REFERENCE_SOUND_SPEED_ATTR!r} is empty or undecodable."
        )
    return float(text)


def lattice_config_from_attrs(attrs: Mapping[str, Any]) -> dict[str, Any]:
    """
    Parse the stamped ``lattice`` attribute, a JSON object.

    Args:
        attrs: The attributes of the file.

    Returns:
        The lattice config, a dict with at least ``type``.

    Raises:
        KeyError: If the attribute is missing, empty or undecodable.
        ValueError: If the JSON is not a lattice config dict.
    """
    raw = attrs.get(LATTICE_ATTR)
    if raw is None:
        raise KeyError(
            f"Rollout is missing required attr {LATTICE_ATTR!r}. "
            "A rollout written by a learned surrogate carries no lattice "
            "metadata, because a surrogate has no velocity set; anything else "
            "predates the attr and needs re-simulating with a current build."
        )
    text = attr_as_str(raw)
    if not text:
        raise KeyError(f"Rollout attr {LATTICE_ATTR!r} is empty or undecodable.")
    payload = json.loads(text)
    if not isinstance(payload, dict) or not payload.get("type"):
        raise ValueError(
            f"Rollout attr {LATTICE_ATTR!r} must be a lattice config dict."
        )
    return payload
