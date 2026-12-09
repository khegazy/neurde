# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The local dynamic gradient Smagorinsky model (DGSM) [@Rozema2022].

The file holds ``DynamicGradientSmagorinsky``, after [@Rozema2022].
It is a Smagorinsky model whose constant is found from the resolved flow itself, cell by
cell, without averaging in a homogeneous direction.

The math of the viscosity is ``dynamic_eddy_viscosity`` in :mod:`neurde.subgrid.eddy`,
shared with the finite-volume step. This file is the lattice side. It subclasses
``VelocityGradientClosure`` and registers the closure as ``dynamic_gradient_smagorinsky``,
one closure for each file, like its siblings.

The gradient Smagorinsky model replaces the strain rate of Smagorinsky's model by the
velocity gradient, ``tau_ij - tau_kk delta_ij / 3 = -2 C Delta^2 |grad u| d_j u_i`` with
``|grad u| = sqrt(2 d_i u_j d_i u_j)``. The Germano identity between the grid filter
(overbar, width ``Delta``) and a test filter (tilde) then gives the constant in the least
squares sense,

    C = max(L_ij M'_ij / (M'_kl M'_kl), 0),    L_ij = (u_i u_j)~ - u~_i u~_j,
    M'_ij = -2 (alpha Delta)^2 |grad u~| d_j u~_i + 2 Delta^2 (|grad u| d_j u_i)~,

where ``alpha Delta`` is the width of the grid filter and the test filter applied in turn.
The local constant of the dynamic Smagorinsky model is singular wherever the strain
vanishes and the velocity gradient does not (a solid rotation). This model is bounded to
leading order (their Eq. 35-36). It needs no average and so no homogeneous direction. It
clips its negative values at zero.

The test filter is the second-order central discretization of a box filter of twice the
grid spacing, ``(1/4, 1/2, 1/4)`` on each axis. The value ``alpha = 2`` is the one they use
for their incompressible, staggered, second-order finite-volume code. ``alpha`` encodes how
the filter of the numerics relates to the test filter. On the LBM it is therefore the one
parameter to probe and not a settled value.

Three points are ours and not the paper's.

* The eddy viscosity folded into the relaxation time is the scalar of their symmetric
  form [@Rozema2022, Eq. 30], ``nu_t = 2 C Delta^2 |grad u|``. They report that it gives practically
  identical results (the data are not shown). The relaxation ``tau_eff = tau + nu_t /
  theta`` needs a scalar [@Malaspinas2012, Sec. 5.2].
* The contraction of ``L`` and ``M'`` is over their deviatoric parts, where [@Rozema2022, Eq. 32]
  contracts the full tensors. The two are the same for an incompressible flow. The
  eddy-viscosity model has nothing to say of the isotropic part of a weakly compressible
  one.
* The quotient is guarded against a zero denominator by the smallest normal number and not
  by a tiny added constant. ``M'`` is a square of the gradient, and the gradient of a
  lattice flow is already small.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import torch

from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec, mesoscopic
from neurde.solver.lbm.subgrid.eddy.gradient import VelocityGradientClosure
from neurde.solver.lbm.subgrid.eddy.registry import register_eddy_closure
from neurde.subgrid.eddy import dynamic_eddy_viscosity

if TYPE_CHECKING:
    pass


@register_eddy_closure("dynamic_gradient_smagorinsky")
class DynamicGradientSmagorinsky(VelocityGradientClosure):
    """
    The local dynamic gradient Smagorinsky closure.

    Args:
        config: The closure type and its settings.
        numeric: The device and the precision of the run.
        lattice: The lattice of the solver.
    """

    viscosity_flops = 120

    @classmethod
    def variables(cls) -> tuple[VariableSpec, ...]:
        """
        List what the closure writes on the carrier.

        Returns:
            The subgrid time scale and the dynamic constant, both recorded.
        """
        return (
            *super().variables(),
            mesoscopic("dynamic_constant", owner=cls.__name__, record=True),
        )

    @override
    def eddy_viscosity(self, velocity: torch.Tensor, fields: Fields) -> torch.Tensor:
        viscosity, constant = dynamic_eddy_viscosity(velocity, self.spacing)
        fields.mesoscopic["dynamic_constant"] = constant
        return viscosity
