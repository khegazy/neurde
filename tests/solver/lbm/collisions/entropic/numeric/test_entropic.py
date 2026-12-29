# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The entropic Newton collision (`neurde.solver.lbm.collisions.entropic.numeric.newton`): the
scale it writes is a function of this step's populations alone, and carries no graph
back to the scale the last step left on the carrier.

`entropic_scale` is both the field the model writes and, to a step that read it, the field a
rollout under `train_collision` would chain every step's graph through. The model reads none
of it: each cell's root is found from its own `(F, Feq)`.
"""

from __future__ import annotations

import pytest
import torch
from neurde.fields import Fields
from neurde.fields.variables.scoped import component_variables
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK
from neurde.solver.lbm.collisions.entropic.numeric.entropy_root import EntropyAlpha
from neurde.solver.lbm.collisions.entropic.numeric.newton import (
    EntropicNewtonRaphson,
)
from tests.support.solvers import standalone_collision_for


def entropic_carrier(scale: torch.Tensor | None) -> Fields:
    """A carrier holding one cell's worth of what the model reads; ``G`` is declared
    for a test that collides a second population."""
    catalog = component_variables(
        spatial_ndim=2,
        dist_labels=("F", "Feq", "F_collided", "G", "Geq", "G_collided"),
        observable_labels=("density", "velocity", "temperature"),
        mesoscopic_labels=("time_scale",),
    ).with_variables(*EntropicBGK.variables(2))
    weights = torch.full((1, 9, 2, 2), 1.0 / 9.0, dtype=torch.float64)
    mesoscopic: dict[str, torch.Tensor] = {
        "time_scale": torch.full((1, 1, 2, 2), 0.6, dtype=torch.float64),
    }
    if scale is not None:
        mesoscopic["entropic_scale"] = scale
    return Fields.build(
        catalog=catalog,
        dists={"F": weights.clone(), "Feq": weights.clone()},
        mesoscopic=mesoscopic,
        observables={
            "density": torch.ones((1, 1, 2, 2), dtype=torch.float64),
            "temperature": torch.full((1, 1, 2, 2), 1.0 / 3.0, dtype=torch.float64),
        },
        units="lattice",
        data_normalization="none",
    )


def test_a_scale_already_on_the_carrier_does_not_start_the_solve() -> None:
    """``F == Feq`` is BGK whatever the carrier held."""
    model = standalone_collision_for("testing/minimal_weakly", task="simulate")
    fields = entropic_carrier(torch.full((1, 1, 2, 2), 1.7, dtype=torch.float64))

    model(fields)

    assert torch.equal(
        fields.mesoscopic["entropic_scale"],
        torch.full((1, 1, 2, 2), 2.0, dtype=torch.float64),
    )


def test_this_steps_scale_is_not_attached_to_last_steps() -> None:
    """Differentiating this step's output must not reach the tensor the previous step
    left behind, or a ``train_collision`` rollout retains every step's graph."""
    model = standalone_collision_for("testing/minimal_weakly", task="simulate")
    seeded = torch.full((1, 1, 2, 2), 1.7, dtype=torch.float64, requires_grad=True)
    fields = entropic_carrier(seeded)

    model(fields)
    out = fields.mesoscopic["entropic_scale"]
    if out.grad_fn is not None:
        out.sum().backward()

    assert seeded.grad is None


def test_a_solves_statistics_are_read_off_the_roots_on_the_device() -> None:
    """Mean, p95 and peak of the steps a cell took (a converged cell counts one more),
    the share of cells that converged, the largest last step, the cells that were
    projected or did not converge per pass of the slowest, and those that ran out of
    iterations (not the ones the model gave up on)."""
    model = standalone_collision_for("testing/minimal_weakly", task="simulate")
    assert isinstance(model, EntropicNewtonRaphson)
    limit = model.max_iterations
    cells = (4,)
    root = EntropyAlpha(
        alpha=torch.full(cells, 2.0, dtype=torch.float64),
        converged=torch.tensor([True, True, True, False]),
        iterations=torch.tensor([0, 1, 2, limit], dtype=torch.int32),
        step=torch.tensor([1e-9, 1e-3, 5e-9, 0.2], dtype=torch.float64),
        projected=torch.tensor([False, True, False, False]),
        iterations_run=limit,
    )

    ran_out = model.step_stats(root, torch.zeros(cells, dtype=torch.bool))
    gave_up = model.step_stats(root, torch.tensor([False, False, False, True]))

    mean = (1 + 2 + 3 + limit) / 4
    expected = [mean, float(limit), float(limit), 0.75, 0.2, 0.25 / limit, 0.25 / limit]
    assert ran_out.tolist() == pytest.approx([*expected, 0.25])
    assert gave_up.tolist() == pytest.approx([*expected, 0.0])


def failed_carrier() -> Fields:
    """:func:`entropic_carrier` with a negative population in cell ``(0, 0)``, where
    ``H`` is not defined, and a second population ``G`` off its equilibrium."""
    fields = entropic_carrier(None)
    F = fields.dists["F"]
    F[0, :, 1, :] *= 1.0 + 0.05 * torch.linspace(-1.0, 1.0, 9, dtype=F.dtype)[:, None]
    F[0, 3, 0, 0] = -0.01
    fields.dists["G"] = F.abs() * 1.1
    fields.dists["Geq"] = fields.dists["Feq"].clone()
    return fields


def test_on_a_forced_step_a_cell_fails_by_the_equilibrium_without_the_force() -> None:
    """A negative ``Feq`` of the carrier alone leaves the solve of the cell standing."""
    model = standalone_collision_for("testing/minimal_weakly", task="simulate")
    fields = entropic_carrier(None)
    state_equilibrium = fields.dists["Feq"].clone()
    fields.dists["Feq"][0, 3, 0, 0] = -0.01

    model(fields, dist_label="F", state_equilibrium=state_equilibrium)

    scale, tau = fields.mesoscopic["entropic_scale"], fields.mesoscopic["time_scale"]
    assert scale[0, 0, 0, 0] != 2.0 * tau[0, 0, 0, 0]


def test_a_failed_cell_relaxes_to_its_equilibrium_with_a_scale_of_two_tau() -> None:
    """The end of the collide stores ``alpha = 2 tau`` in the failed cell and relaxes it
    again with that scale (M20 of the filter plan): ``F + (Feq - F)``, bit for bit what
    the collision gave it before ``acting_cell_map`` existed. A later population relaxes
    once, with that scale (M23)."""
    model = standalone_collision_for("testing/minimal_weakly", task="simulate")
    assert isinstance(model, EntropicNewtonRaphson)
    fields = failed_carrier()
    tau = fields.mesoscopic["time_scale"]

    model(fields, dist_label="F")
    scale = fields.mesoscopic["entropic_scale"]
    model(fields, dist_label="G")

    failed = torch.zeros_like(scale, dtype=torch.bool)
    failed[0, 0, 0, 0] = True
    assert torch.equal(model.acting_cell_map(failed_carrier()), ~failed)
    F, Feq = fields.dists["F"][:, :, 0, 0], fields.dists["Feq"][:, :, 0, 0]
    assert torch.equal(fields.dists["F_collided"][:, :, 0, 0], F + (Feq - F))
    assert torch.equal(scale[failed], 2.0 * tau[failed])
    assert (scale[0, 0, 1, :] != 2.0 * tau[0, 0, 1, :]).all()
    G, Geq = fields.dists["G"], fields.dists["Geq"]
    torch.testing.assert_close(
        fields.dists["G_collided"], G + (Geq - G) / (2.0 * tau / scale)
    )
