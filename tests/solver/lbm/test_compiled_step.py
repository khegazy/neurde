# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""A compiled LBM step is whole: nothing a step does makes Dynamo split it into graphs
(each split is a graph of its own, with eager code and a gradient sum between them), and
the FLOPs it counts are the eager run's. A step with a wall obstacle is whole
too, and so is one with domain faces. Dynamo alone captures here, so no compiler
toolchain is needed (`tests.support.externals.dynamo_graphs`)."""

from __future__ import annotations

import pytest
import torch
from tests.support.cases import compose_case
from tests.support.externals import RecordingTracker, dynamo_graphs
from tests.support.rollout_files import simulate

# No cadence log inside the run: a log reads the statistics and so settles the FLOPs that
# the run half would otherwise settle every step.
SMALL = ("discretization.spatial.grid=[8,8]", "runtime_logging.every_n=1000")
CASES = {
    "bgk": ("testing/minimal", *SMALL),
    "shallow-water": ("testing/minimal_swe", *SMALL),
    "levermore-g": ("testing/minimal_compressible", *SMALL),
    "sod": ("sod/subsonic", "discretization.spatial.grid=[16,5]", SMALL[1]),
    "cylinder-wall": (
        "acoustic/flow_cylinder",
        "discretization.spatial.grid=[100,60]",
        "obstacles.0.center.cell=[30,30]",
        "obstacles.0.radius=6",
        "physics.forcing_term.sources.0.position.cell=[80,15]",
        SMALL[1],
    ),
    "cylinder-faces": (
        "flow_around_objects/cylinder_acoustic",
        "discretization.spatial.grid=[120,80]",
        "obstacles.0.center.cell=[40,40]",
        "obstacles.0.radius=8",
        "~boundary_conditions.x.high.absorbing",
        "~boundary_conditions.x.low.absorbing",
        "~boundary_conditions.y.high.absorbing",
        "~boundary_conditions.y.low.absorbing",
        SMALL[1],
    ),
}


def run_for(case: tuple[str, ...], steps: int, *, task: str = "simulate"):
    return compose_case(
        case[0],
        [*case[1:], f"discretization.temporal.grid={steps}"],
        task=task,
    )


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_a_compiled_step_has_no_graph_break(
    case: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The FLOP counts, the body-force read and the obstacle, face and halo stages of a
    case that has none are all traced into the step, not skipped by it."""
    with dynamo_graphs(monkeypatch) as graphs:
        simulate(run_for(case, 4), compile=True)

    assert graphs.breaks == {}


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_a_compiled_step_is_not_traced_again_once_it_is_warm(
    case: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The FLOPs wait on the bag until the run half settles them each step, so the graph
    is guarded on an empty list; counting at the call instead recompiles every step."""
    traced = []
    for steps in (6, 12):
        with dynamo_graphs(monkeypatch) as graphs:
            simulate(run_for(case, steps), compile=True)
        traced.append(len(graphs.sizes))

    assert traced[0] == traced[1]


@pytest.mark.parametrize("case", ["bgk", "levermore-g"])
def test_a_compiled_step_counts_the_flops_an_eager_one_does(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def flops(*, compiled: bool) -> dict[str, float]:
        tracker = RecordingTracker()
        simulate(run_for(CASES[case], 5), tracker=tracker, compile=compiled)
        return {k: v for k, v in tracker.run_scalars.items() if k.startswith("flops/")}

    eager = flops(compiled=False)
    with dynamo_graphs(monkeypatch):
        compiled = flops(compiled=True)

    assert eager["flops/cumulative"] > 0
    assert compiled == eager


# The obstacle and face stages read the integer clock (`time_index`) of the carrier through
# `CellSet.gather_observables`. Dynamo guards on its value, and makes it dynamic after one
# retrace. A step with those stages is therefore traced twice, and not more often: the
# warm test above holds that.
@pytest.mark.parametrize(
    "case",
    [v for k, v in CASES.items() if not k.startswith("cylinder")],
    ids=[k for k in CASES if not k.startswith("cylinder")],
)
def test_a_compiled_step_is_traced_once(
    case: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The first steps of a run write leaves that the initial state lacks and move the ones
    that a step deletes and writes again, and the consistent seed builds a carrier of
    its own for each iterate.

    A step compiled at once is traced again for each of them, and a graph that is traced
    again has the node count it had before.
    """
    with dynamo_graphs(monkeypatch) as graphs:
        simulate(run_for(case, 8), compile=True)

    assert len(graphs.sizes) == len(set(graphs.sizes))


# A cylinder, whose solid cells a collision skips. It has no sound source, which only
# some collisions take.
CYLINDER = (
    "flow_around_objects/cylinder_acoustic",
    "~physics.forcing_term",
    "discretization.spatial.grid=[120,80]",
    "obstacles.0.center.cell=[40,40]",
    "obstacles.0.radius=8",
    SMALL[1],
)
DENSE_CELLS = "{type: threshold, variable: density, cutoff: 1.0}"
"""A filter that keeps the cells above the mean density, so a number of them known
only at run time."""
SKIPPING_SOLIDS = {
    "piecewise": ("collision=entropic/numeric/piecewise",),
    "entropy_limiter": (
        "collision=entropic/numeric/entropy_limiter",
        "collision.mode=trim",
    ),
    "mrt": ("collision=mrt/mrt",),
    "kbc": ("collision=kbc/numeric/closed_form",),
    "kbc_mlp": (
        "model=kbc_mlp",
        "collision=kbc/numeric/closed_form",
    ),
    "entropic_mlp": (
        "model=entropic_mlp",
        "collision=entropic/numeric/piecewise",
    ),
    "entropic_mlp_filtered": (
        "model=entropic_mlp",
        "collision=entropic/numeric/piecewise",
        f"+model.collision.filter={DENSE_CELLS}",
    ),
    "corbetta": (
        "model=corbetta",
        "model.collision.populations=[F]",
        "collision=bgk/bgk",
    ),
    # The filter keeps every fluid cell: an untrained network beside BGK cells at the
    # relaxation time of this case, 0.501, makes the density negative within three steps.
    "corbetta_filtered": (
        "model=corbetta",
        "model.collision.populations=[F]",
        "collision=bgk/bgk",
        "+model.collision.filter={type: threshold, variable: density, cutoff: 0.0}",
    ),
    # The solve itself runs outside the compiler, which is no break of a dynamic shape.
    "newton_filtered": (
        "collision=entropic/numeric/newton",
        f"+collision.filter={DENSE_CELLS}",
    ),
}


@pytest.mark.parametrize(
    "collision", SKIPPING_SOLIDS.values(), ids=SKIPPING_SOLIDS.keys()
)
def test_a_collision_with_solid_cells_has_no_shape_that_depends_on_data(
    collision: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The number of fluid cells is known at run time, so selecting them by it would
    split the compiled step."""
    case, *rest = CYLINDER
    # ``eval`` runs the collision of a named model. ``simulate`` runs the case's.
    run = run_for((case, *collision, *rest), 4, task="eval")
    assert run.deploy == any(override.startswith("model=") for override in collision)
    # ``eval`` files a run under the dataset it read, and this one changes its physics.
    run.simulation.simulation_subdir = None
    # The network is untrained. About 1 draw of its weights in 30 makes the run diverge.
    torch.manual_seed(0)

    with dynamo_graphs(monkeypatch) as graphs:
        simulate(run, compile=True)

    assert [reason for reason in graphs.breaks if "Dynamic shape" in reason] == []
