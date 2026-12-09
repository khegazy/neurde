# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Validate the continuum IBM options of an obstacle (``obstacles[].ibm``).

The file holds :class:`ContinuumIBMSpec`, the options that apply when the
``enforcement`` of an obstacle is ``continuum_ibm``. The obstacle loader,
``neurde.obstacles.immersed`` and ``neurde.ibm.forcing`` import it.

It is separate from the wall policy in ``walls.py``, so a reader of one block does not
import the other.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ContinuumIBMSpec(BaseModel):
    """The Peskin-style IBM options of a ``continuum_ibm`` obstacle."""

    model_config = ConfigDict(extra="forbid")

    # The delta kernel that spreads the force and interpolates the velocity: a name in
    # ``DELTA_KERNELS`` (``peskin_3``, ``peskin_4``, ``peskin_6``, ``cosine_1_5``,
    # ``yang_peskin_3``, ``yang_peskin_4``, ``yang_cosine`` and any kernel that a plugin
    # registers). The validator checks the name against the registry as it is when the
    # case is validated.
    delta: str = "peskin_4"
    # What the cells inside the body do. ``fluid`` has surface markers only.
    # ``volume_forced`` adds a direct force on the deep interior. ``blanked`` holds a
    # fixed state there.
    interior: Literal["fluid", "volume_forced", "blanked"] = "fluid"
    # The shrink of the interior mask that ``interior: blanked`` applies.
    blanked_shrink: float = 1.0
    # The target spacing of the surface markers.
    marker_spacing: float = Field(default=1.0, gt=0.0)
    # The gain of the direct force. The acceleration multiplies it.
    stiffness: float = 1.0
    # The acceleration factor of the direct forcing. 1 is single-shot, unaccelerated
    # direct forcing. ``auto`` sets ``1 / C_s``, the direct-force error factor of the delta
    # kernel [@Gsell2019; @Gsell2021].
    acceleration: float | Literal["auto"] = 1.0
    # The number of direct-forcing iterations. A value above 1 enables multi-direct
    # residuals.
    force_iterations: int = Field(default=1, ge=1)
    # The faces of a box obstacle that carry markers.
    # ``None`` and ``all`` keep every face. ``channel`` keeps only the face toward the
    # middle of the domain in y, for a horizontal Couette plate. A list names the faces.
    faces: (
        Literal["all", "channel"]
        | list[Literal["y_low", "y_high", "x_low", "x_high"]]
        | None
    ) = None
    # The rule for the spreading weight of each marker. ``none`` uses the geometric
    # spacing. ``reciprocal``, ``row_sum`` and ``diagonal`` calibrate it from the delta
    # kernel.
    weight_calibration: Literal["none", "reciprocal", "row_sum", "diagonal"] = "none"
    # The energy coupling. ``none`` and ``t_passive`` set no wall temperature.
    # ``isothermal`` and ``hybrid_dirichlet`` need ``wall_temperature``.
    # ``hybrid_neumann`` takes ``wall_temperature_gradient``.
    thermal: Literal[
        "none", "t_passive", "isothermal", "hybrid_neumann", "hybrid_dirichlet"
    ] = "none"
    # The wall temperature of an ``isothermal`` or ``hybrid_dirichlet`` body, in the
    # case's units. Those two require it.
    wall_temperature: float | None = None
    # The normal temperature gradient ``Q_B = (T_IP - T_GN) / 2h`` of a
    # ``hybrid_neumann`` body, in the case's units: a temperature per length, which is
    # what the ghost-node fill computes. 0 is adiabatic.
    wall_temperature_gradient: float = 0.0
    # Where a ``hybrid_dirichlet`` body imposes the temperature. ``ghost`` fills the
    # ghost nodes and ``fluid`` clamps the fluid rim.
    dirichlet_side: Literal["ghost", "fluid"] = "ghost"
    # The support of the marker and grid transfer. ``isotropic`` is two-sided.
    # ``onesided`` uses the fluid half-space and ``onesided_solid`` the solid one.
    # ``onesided_mls`` uses moving least squares on fluid neighbours.
    transfer: Literal["isotropic", "onesided", "onesided_solid", "onesided_mls"] = (
        "isotropic"
    )
    # Reconstructs the Dirichlet targets at the inward-shifted effective boundary
    # (FODIBM-R). It requires ``transfer: onesided_solid``.
    target_reconstruction: bool = False
    # The distance from a marker along its normal to the fluid probe of the target
    # reconstruction.
    projection_distance: float = Field(default=1.5, gt=0.0)
    # The polynomial basis of the shape functions of ``transfer: onesided_mls``.
    mls_basis: Literal["constant", "linear"] = "linear"
    # Repairs the shape functions that leave ``[mls_psi_min, mls_psi_max]`` by Problem D
    # of [@Bhalla2021], solved with SciPy.
    mls_bound_weights: bool = False
    # The lower bound of the shape functions, when ``mls_bound_weights`` is true.
    mls_psi_min: float = 0.0
    # The upper bound of the shape functions, when ``mls_bound_weights`` is true.
    # ``None`` means no upper bound.
    mls_psi_max: float | None = None
    # The rigid spin of the body: the scalar ``omega_z`` in 2D, or the vector
    # ``(omega_x, omega_y, omega_z)`` in 3D, in radians per unit of the case's time.
    # ``None`` means no spin.
    angular_velocity: float | list[float] | None = None

    @field_validator("delta")
    @classmethod
    def _delta_is_a_registered_kernel(cls, name: str) -> str:
        """Refuse a kernel name that ``DELTA_KERNELS`` does not hold, and list them."""
        # The registry sits in ``neurde.ibm.delta``, which is in the layer table of
        # ``scripts/layering.py`` at the bottom: its own file imports only torch. The
        # import is here and not at the top, because ``neurde.ibm`` imports this module.
        from neurde.ibm.delta import get_delta_kernel

        get_delta_kernel(name)
        return name

    @model_validator(mode="after")
    def _thermal_wall_temperature(self) -> Self:
        """Require the options that a thermal, side or transfer choice depends on."""
        if (
            self.thermal in ("isothermal", "hybrid_dirichlet")
            and self.wall_temperature is None
        ):
            raise ValueError(
                "ibm.wall_temperature is required when ibm.thermal is "
                "isothermal or hybrid_dirichlet"
            )
        if self.dirichlet_side != "ghost" and self.thermal != "hybrid_dirichlet":
            raise ValueError(
                "ibm.dirichlet_side is only valid with ibm.thermal: hybrid_dirichlet"
            )
        if self.target_reconstruction and self.transfer != "onesided_solid":
            raise ValueError(
                "ibm.target_reconstruction requires ibm.transfer: onesided_solid "
                "(Mao FODIBM-R; arXiv:2607.07432)"
            )
        return self
