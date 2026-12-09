# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The reference attributes of a grouped rollout: the group, the case id and gamma.

The file defines ``ReferenceAttrs``, the three attributes stamped on grouped rollouts,
and ``parse_reference_attrs``, which reads them from HDF5 or BP attributes.

The grouped reader uses it, and ``reference_metadata.py`` writes the same keys, so the
read side stays under ``read/``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from neurde.io.rollout.attrs import CASE_ID_ATTR, GAMMA_ATTR, GROUP_ATTR
from neurde.io.rollout.scan import attr_as_str

REFERENCE_ATTR_KEYS = (GROUP_ATTR, CASE_ID_ATTR, GAMMA_ATTR)


@dataclass(frozen=True)
class ReferenceAttrs:
    """
    The analytic-reference metadata stamped on grouped rollouts.

    An absent string attribute is ``""``, and an absent ``gamma`` is ``math.nan``.

    Args:
        group: The group of the case, ``simulations/<group>/``.
        case_id: The YAML ``id`` within that group.
        gamma: The ``gamma`` attribute of the analytic reference.
    """

    group: str = ""
    case_id: str = ""
    gamma: float = math.nan

    def missing(self) -> tuple[str, ...]:
        """
        List the attributes that are still unset for the analytic overlay.

        Returns:
            The names ``group`` and ``gamma``, each when unset. The case id is not
            required.
        """
        out: list[str] = []
        if not self.group:
            out.append(GROUP_ATTR)
        if math.isnan(self.gamma):
            out.append(GAMMA_ATTR)
        return tuple(out)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ReferenceAttrs):
            return NotImplemented
        gamma_eq = (
            math.isnan(self.gamma) and math.isnan(other.gamma)
        ) or self.gamma == other.gamma
        return self.group == other.group and self.case_id == other.case_id and gamma_eq

    def __hash__(self) -> int:
        gamma_key = None if math.isnan(self.gamma) else self.gamma
        return hash((self.group, self.case_id, gamma_key))


def parse_reference_attrs(raw: Mapping[str, object]) -> ReferenceAttrs:
    """
    Parse the reference attributes from a backend attribute mapping.

    Args:
        raw: The attributes by name, from HDF5 or BP.

    Returns:
        The attributes, with the defaults of :class:`ReferenceAttrs` for absent keys.
    """
    gamma_raw = raw.get(GAMMA_ATTR)
    gamma = math.nan if gamma_raw is None else float(attr_as_str(gamma_raw) or math.nan)
    return ReferenceAttrs(
        group=attr_as_str(raw.get(GROUP_ATTR)) or "",
        case_id=attr_as_str(raw.get(CASE_ID_ATTR)) or "",
        gamma=gamma,
    )
