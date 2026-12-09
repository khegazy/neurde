# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define LatticeConfig, the ``lattice:`` block that names the velocity set of a run.

The block holds the velocity-set name ``D{d}Q{q}``, the shifts, the static-weights flag
and the reference temperature. A validator checks the name and the reference temperature
against :mod:`neurde.lattice.velocity_set`.

The file is separate because most of the library imports it and ``neurde.public`` lists
it. The validator imports ``neurde.lattice.velocity_set`` inside the function, so the
config layer loads without the lattice package.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class LatticeConfig(BaseModel):
    """
    The velocity set that a run steps on, by name.

    ``type`` is ``D{d}Q{q}``. It is a product of 1-D rules when ``q`` is the power ``d``
    of a node count (``D2Q9``, ``D3Q27``, ``D2Q16``, ``D2Q25``, ``D2Q49``). See
    :mod:`neurde.lattice.velocity_set`.

    ``reference_temperature`` is stated only where the mathematics leaves it free. An
    integer rule of 5, 9, ... nodes has no temperature at which it is exact one moment
    further. So ``D2Q25`` needs one, and ``1`` is the common choice. Every other set
    fixes it, and a stated one is refused.

    Examples:
        >>> from neurde.api.config import LatticeConfig
        >>> lattice = LatticeConfig(type="d2q9")
        >>> lattice.type, lattice.shifts
        ('D2Q9', [0.0, 0.0])
        >>> LatticeConfig(type="D2Q25", reference_temperature=1.0).reference_temperature
        1.0

        A set that fixes its temperature refuses a stated one:

        >>> from pydantic import ValidationError
        >>> try:
        ...     LatticeConfig(type="D2Q9", reference_temperature=1.0)
        ... except ValidationError as error:
        ...     print(error.errors()[0]["msg"])
        Value error, the 3-node integer rule is fixed at ...
    """

    # This is metadata about the config, not needed in the yaml files.
    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    # The name ``D{d}Q{q}``. The validator upper-cases it.
    type: str
    # One shift for each axis, added to the node velocities. Unset means no shift.
    shifts: list[float] | None = None
    # True uses the static weights at every temperature. False uses the weights of the
    # temperature of the flow.
    use_static_weights: bool = False
    # The lattice temperature ``T_L`` of the velocity set. ``None`` takes the value that
    # the node rule fixes. A set of 5, 9, ... nodes per axis requires it.
    reference_temperature: float | None = None

    @field_validator("type")
    @classmethod
    def _canonical_name(cls, value: str) -> str:
        return value.upper()

    @model_validator(mode="after")
    def _resolve_set(self) -> LatticeConfig:
        from neurde.lattice.velocity_set import velocity_set

        spec = velocity_set(self.type, self.reference_temperature)
        if self.shifts is None:
            self.shifts = [0.0] * spec.D
        return self
