# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The learned magnetic-induction equilibrium (`...equilibriums.learned_closure.mhd_g_methods`)
as `get_model` builds it from the MHD case: each method variant's closure is its
method's output, labelled with the identity renormalisation."""

from __future__ import annotations

import pytest
import torch
from neurde.equilibrium_closures.learned.mhd_g_methods import (
    MhdGPercompCoeffMethod,
    MhdGSharedCoeffVecHeadMethod,
    MhdGTraceless2x2Method,
)
from neurde.fields import Fields
from tests.support.solvers import learned_equilibrium_for

MHD = "testing/minimal_mhd"
SHARED = "activation: tanh, coeff_layers: [4,8,8], basis_layers: [2,8,8]"
TRACELESS = (
    "activation: tanh, coeff_layers: [4,8,8], basis_layers: [2,8,8], "
    "head_layers: [4,8,3], constraint_mode: traceless"
)


def gmag_observables() -> dict[str, torch.Tensor]:
    velocity = torch.tensor(
        [[[[0.00, 0.04], [-0.02, 0.01]], [[0.03, -0.01], [0.02, -0.03]]]],
        dtype=torch.float64,
    )
    magnetic_field = torch.tensor(
        [[[[0.10, 0.12], [0.08, 0.11]], [[-0.05, 0.02], [0.03, -0.04]]]],
        dtype=torch.float64,
    )
    return {"velocity": velocity, "magnetic_field": magnetic_field}


@pytest.mark.parametrize(
    ("method", "settings", "method_cls"),
    [
        pytest.param(
            "mhd_g_percomp_coeff", SHARED, MhdGPercompCoeffMethod, id="percomp"
        ),
        pytest.param(
            "mhd_g_shared_coeff_vec_head",
            SHARED,
            MhdGSharedCoeffVecHeadMethod,
            id="shared-vec-head",
        ),
        pytest.param(
            "mhd_g_traceless2x2", TRACELESS, MhdGTraceless2x2Method, id="traceless"
        ),
    ],
)
def test_gmag_identity_closure_is_the_method_output(
    method: str, settings: str, method_cls: type
) -> None:
    overrides = (
        "~model.equilibrium_closure.Gmag.method",
        f"+model.equilibrium_closure.Gmag.method={{type: {method}, {settings}}}",
    )
    model = learned_equilibrium_for(MHD, *overrides, population="Gmag")
    observables = gmag_observables()
    fields = Fields.build(
        catalog=None,
        dists={},
        mesoscopic={},
        observables=observables,
        units="lattice",
        normalization_type="none",
    )

    model(fields)

    features = torch.concatenate(
        [observables[name] for name in model.input_spec.input_observables], dim=1
    )
    expected = model.method(features, model.lattice.velocities, model.context.grid.D)
    torch.testing.assert_close(fields.dists["Gmageq"], expected)
    assert isinstance(model.method, method_cls)


def test_the_vector_layout_refuses_a_renormalization_that_is_not_a_vector_one() -> None:
    with pytest.raises(
        ValueError, match="vector equilibrium renormalization 'exponential'"
    ):
        learned_equilibrium_for(
            MHD,
            "model.equilibrium_closure.Gmag.renormalization=exponential",
            population="Gmag",
        )
