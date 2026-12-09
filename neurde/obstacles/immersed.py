# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The state of a continuum immersed-boundary obstacle: its geometry, markers and options.

The solvers' IBM managers, `neurde.ibm` and the loader import `ContinuumIBMObstacle`.
`CaseObstacles` holds it too. It is a separate file from `neurde.ibm`, which imports it,
so that the case-level obstacle set does not import the IBM manager.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from torch import Tensor

from neurde.config.common.obstacles import ContinuumIBMSpec
from neurde.obstacles.bound import BoundObstacle

if TYPE_CHECKING:
    from neurde.ibm.fixed_region import FixedEquilibriumRegion
    from neurde.ibm.ghost_neumann import GhostNeumannStencil
    from neurde.ibm.mls import MlsStencil


@dataclass
class ContinuumIBMObstacle(BoundObstacle):
    """
    One continuum-IBM solid: its geometry, its IBM options and its marker state.

    Args:
        control_id: The name that a runtime control and the recorded outputs use for the
            obstacle.
        ibm: The IBM options of the obstacle.
        positions: The marker positions, shape ``(N, D)``. The IBM manager places them.
        delta_s: The weight ``Δs`` of each marker, shape ``(N,)``. The IBM manager sets
            it from the marker spacing and can calibrate it with
            ``ibm.weight_calibration``.
        normals: The outward (solid to fluid) unit normals of the markers, shape
            ``(N, D)``. The one-sided transfers require them.
        mls_stencil: The precomputed MLS shape functions. Set when ``ibm.transfer`` is
            ``onesided_mls``.
        radius_dot: The instantaneous radius rate ``Rdot`` of the markers of a Cylinder
            or a Sphere. The marker velocity ``u_d`` gains ``Rdot n``, with ``n`` the
            outward unit normal. A runtime control sets it when
            ``geometry.<id>.params.radius`` moves. It is 0 in a step that does not
            update the radius.
        angular_velocity: The rigid spin of a blanked or marker obstacle: the scalar
            ``ωz`` in 2D, or the length-3 ``ω`` in 3D, in radians per step. The manager
            converts it from ``ibm.angular_velocity``.
        prescribed_temperature: The wall temperature for ``isothermal`` and
            ``hybrid_dirichlet`` obstacles, in lattice units. The manager converts it from
            ``ibm.wall_temperature``.
        prescribed_wall_temperature_gradient: The temperature gradient ``Q_B`` of a
            ``hybrid_neumann`` obstacle, in lattice units. The manager converts it from
            ``ibm.wall_temperature_gradient``.
        stated_wall_velocity: The wall velocity that a case hook states before the run
            builds, one entry per axis, in the case's units (m/s in SI). The manager
            converts it to ``wall_velocity``, in cells per step, when it sets the
            obstacle up. ``None`` states none.
        fixed_region: The inactive solid reservoir when ``ibm.interior`` is ``blanked``.
        ghost_stencil: The ghost-node stencil when ``ibm.thermal`` is ``hybrid_neumann``
            or ``hybrid_dirichlet``.
    """

    control_id: str
    ibm: ContinuumIBMSpec = field(default_factory=ContinuumIBMSpec)
    positions: Tensor | None = None
    delta_s: Tensor | None = None
    normals: Tensor | None = None
    mls_stencil: MlsStencil | None = None
    radius_dot: float = 0.0
    angular_velocity: float | list[float] | Tensor | None = None
    prescribed_temperature: float | None = None
    prescribed_wall_temperature_gradient: float = 0.0
    stated_wall_velocity: tuple[float, ...] | None = None
    fixed_region: FixedEquilibriumRegion | None = None
    ghost_stencil: GhostNeumannStencil | None = None

    def transfer_kwargs(self) -> dict[str, Any]:
        """
        Return the keyword arguments of the marker transfer calls.

        The calls are interpolate, spread, multi-direct and SPRINT. The arguments depend
        on ``ibm.transfer``.

        Returns:
            A dict with ``onesided``, ``onesided_side``, ``normals`` and
            ``mls_stencil``. For ``onesided_mls`` it holds the normals and the stencil,
            with ``onesided`` false and the side ``fluid``. For ``onesided`` and
            ``onesided_solid`` it holds the normals, with ``onesided`` true and the side
            ``fluid`` or ``solid``. For any other transfer it holds no normals and no
            stencil.

        Raises:
            ValueError: If ``ibm.transfer`` is ``onesided_mls`` without normals and a
                stencil, or ``onesided`` or ``onesided_solid`` without normals.
        """
        transfer = self.ibm.transfer
        if transfer == "onesided_mls":
            if self.normals is None or self.mls_stencil is None:
                raise ValueError(
                    f"ibm.transfer=onesided_mls requires normals + mls_stencil "
                    f"(obstacle {self.control_id!r})"
                )
            return {
                "onesided": False,
                "onesided_side": "fluid",
                "normals": self.normals,
                "mls_stencil": self.mls_stencil,
            }
        if transfer in ("onesided", "onesided_solid"):
            if self.normals is None:
                raise ValueError(
                    f"ibm.transfer={transfer} requires marker normals "
                    f"(obstacle {self.control_id!r})"
                )
            onesided_side = "solid" if transfer == "onesided_solid" else "fluid"
            return {
                "onesided": True,
                "onesided_side": onesided_side,
                "normals": self.normals,
                "mls_stencil": None,
            }
        return {
            "onesided": False,
            "onesided_side": "fluid",
            "normals": None,
            "mls_stencil": None,
        }
