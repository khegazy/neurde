# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/checkpoints/simulation.py` and the lifecycle saves: what a simulation checkpoint
holds, where it is written, which one a rank resumes from, and the units signature it is
resumed under.

A simulation checkpoint stores the lattice-frame state, so the characteristic scales,
the dimension exponent, the normalization mode and, since the pressure reference, the
physical reference offsets all have to match on resume, or the rollout would continue
under a different gauge and record wrong physical observables.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from neurde.checkpoints.simulation import (
    STATES_SCHEMA_VERSION,
    SimulationCheckpoints,
    assert_checkpoint_units_match,
    load_simulation_checkpoint,
    save_simulation_checkpoint,
    validate_checkpoint_domain_decomposition,
)
from neurde.fields import Fields
from neurde.runtime.distributed.layout import AxisNeighbors, DomainDecomposition
from neurde.simulation.lifecycle import (
    save_control_requested_simulation_checkpoint,
)
from neurde.simulation.rollout_state import RolloutState
from neurde.solver.base import BaseSolver
from tests.support.assertions import assert_close, narrow
from tests.support.rollout_files import interrupted_rollout, simulation_checkpoint_of
from tests.support.solvers import fresh_solver_for, solver_for
from tests.support.strategies import step_counts

P_REF = 1.0e5
WRITER = "testing/minimal_weakly"
AMBIENT_CASE = "acoustic/long_quadrupole"


def solver_with_ambient(p_ref: float) -> BaseSolver:
    """A private SI build of a case whose ambient pressure the units table offsets
    by."""
    return fresh_solver_for(
        AMBIENT_CASE, f"++case.physics.parameters.p_ref={p_ref!r}", variant="SI"
    )


def checkpoint_written_by(solver: BaseSolver, directory: Path) -> dict[str, Any]:
    """The payload of a simulation checkpoint *solver* wrote, read back from disk."""
    path = str(directory / "ckpt.pt")
    save_simulation_checkpoint(
        path,
        Fields.ephemeral(
            dists={"F": torch.zeros(1)}, observables={"density": torch.ones(1)}
        ),
        states={},
        completed_sim_steps_global=5,
        segment_pred_length=5,
        total_pred_length=10,
        units=solver.context.units,
        normalization_type=solver.normalization_type,
    )
    return torch.load(path, weights_only=False)


def test_checkpoint_signature_includes_reference_offsets(tmp_path: Path) -> None:
    engaged = checkpoint_written_by(solver_with_ambient(P_REF), tmp_path)
    bare = checkpoint_written_by(fresh_solver_for(WRITER), tmp_path)

    assert engaged["units_signature"]["reference_offsets"] == {"pressure": P_REF}
    # No offsets -> None, matching pre-extension checkpoints which lack the key.
    assert bare["units_signature"]["reference_offsets"] is None


def test_checkpoint_resume_rejects_mismatched_p_ref(tmp_path: Path) -> None:
    writer = solver_with_ambient(2 * P_REF)
    payload = checkpoint_written_by(writer, tmp_path)
    other = solver_with_ambient(P_REF)

    with pytest.raises(ValueError, match="different normalization context"):
        assert_checkpoint_units_match(
            payload, other.context.units, other.normalization_type
        )

    assert_checkpoint_units_match(
        payload, writer.context.units, writer.normalization_type
    )


def test_checkpoint_signature_without_offsets_accepted(tmp_path: Path) -> None:
    """A checkpoint written before the extension carries no ``reference_offsets`` key;
    it keeps resuming while the current run has no offsets, and not once it engages
    one."""
    solver = fresh_solver_for(WRITER)
    payload = checkpoint_written_by(solver, tmp_path)
    del payload["units_signature"]["reference_offsets"]
    engaged = solver_with_ambient(P_REF)

    assert_checkpoint_units_match(
        payload, solver.context.units, solver.normalization_type
    )
    with pytest.raises(ValueError, match="different normalization context"):
        assert_checkpoint_units_match(
            payload, engaged.context.units, engaged.normalization_type
        )


def test_signature_offset_tolerance(tmp_path: Path) -> None:
    """Offsets equal to float64 rounding match; a relative difference of 1e-9 does
    not."""
    payload = checkpoint_written_by(solver_with_ambient(P_REF), tmp_path)
    rounded = solver_with_ambient(P_REF * (1.0 + 1e-15))
    shifted = solver_with_ambient(P_REF * (1.0 + 1e-9))

    assert_checkpoint_units_match(
        payload, rounded.context.units, rounded.normalization_type
    )
    with pytest.raises(ValueError, match="different normalization context"):
        assert_checkpoint_units_match(
            payload, shifted.context.units, shifted.normalization_type
        )


# ----------------------- the signature a written checkpoint carries ----------------------- #


def test_a_checkpoint_resumes_under_the_signature_it_was_written_with(
    tmp_path: Path,
) -> None:
    writer = solver_for(WRITER)
    payload = checkpoint_written_by(writer, tmp_path)

    assert payload["units_signature"] == {
        **writer.context.units.record(),
        "normalization_type": writer.normalization_type,
    }
    assert (
        assert_checkpoint_units_match(
            payload, writer.context.units, writer.normalization_type
        )
        is None
    )


@pytest.mark.parametrize(
    ("case", "overrides"),
    [
        pytest.param(
            "testing/minimal_weakly",
            (
                "++case.units.system=SI",
                "++case.units.characteristic_scales.density=2.0",
            ),
            id="different_density_gauge",
        ),
        pytest.param(
            "testing/minimal_weakly",
            ("++case.units.system=SI", "++case.discretization.temporal.resolution=0.5"),
            id="different_time_scale",
        ),
        pytest.param("testing/finite_volume_3d_uniform", (), id="different_dimension"),
        pytest.param(
            "testing/minimal_weakly",
            ("++normalization=batch",),
            id="different_normalization_mode",
        ),
    ],
)
def test_a_checkpoint_is_refused_under_a_different_signature(
    tmp_path: Path, case: str, overrides: tuple[str, ...]
) -> None:
    payload = checkpoint_written_by(solver_for(WRITER), tmp_path)
    other = solver_for(case, *overrides)
    with pytest.raises(ValueError, match="different normalization context"):
        assert_checkpoint_units_match(
            payload, other.context.units, other.normalization_type
        )


@pytest.mark.parametrize(
    "payload",
    [{"completed_sim_steps_global": 1}, {"units_signature": None}],
    ids=["no_key", "none"],
)
def test_a_checkpoint_without_a_signature_is_accepted(
    payload: dict[str, object],
) -> None:
    """Checkpoints written before the signature existed carry none and must still
    resume."""
    solver = solver_for(WRITER)
    assert (
        assert_checkpoint_units_match(
            payload, solver.context.units, solver.normalization_type
        )
        is None
    )


# ----------------------- a checkpoint a real interrupted run wrote ----------------------- #

STATEFUL = ("testing/minimal_random_modes", "case.discretization.spatial.grid=[8,8]")


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(stop_at=step_counts(maximum=4))
def test_loading_a_checkpoint_gives_back_the_clock_and_the_component_states_it_saved(
    stop_at: int,
) -> None:
    """A run preempted after *stop_at* steps writes a checkpoint; the clock it holds is
    that step and loading its component sections into a freshly built solver makes that
    solver checkpoint exactly the same states again (forcing carry included)."""
    with tempfile.TemporaryDirectory() as directory:
        rollout = interrupted_rollout(
            *STATEFUL, tmp_path=Path(directory), stop_at=stop_at, steps=6
        )
        payload = load_simulation_checkpoint(
            simulation_checkpoint_of(rollout), torch.device("cpu")
        )

    assert payload["completed_sim_steps_global"] == stop_at
    assert int(narrow(payload["observables"]["time_index"], int)) == stop_at
    saved = payload["states"]["components"]
    assert set(saved) == {"forcing_term"}

    resumed = fresh_solver_for(*STATEFUL)
    resumed.load_component_states(saved)

    assert_close(resumed.checkpoint_component_states(), saved)


def _dd_layout(rank: int = 0, world_size: int = 2) -> DomainDecomposition:
    """Rank *rank* of a two-way split of a 16x8 grid along axis 0."""
    global_start, global_end = (8 * rank, 0), (8 * rank + 8, 8)
    return DomainDecomposition(
        enabled=True,
        rank=rank,
        world_size=world_size,
        periodic=False,
        mesh_shape=(2, 1),
        mesh_coords=(rank, 0),
        sharded_axes=(0,),
        halo_widths=(1, 0),
        global_grid=(16, 8),
        local_grid=(8, 8),
        global_start=global_start,
        global_end=global_end,
        spatial_slice=tuple(
            slice(s, e) for s, e in zip(global_start, global_end, strict=True)
        ),
        axis_neighbors=tuple(AxisNeighbors(None, None) for _ in (16, 8)),
    )


@pytest.mark.parametrize("sharded", [False, True], ids=["whole domain", "one rank"])
def test_a_checkpoint_reads_back_what_it_saved(tmp_path: Path, sharded: bool) -> None:
    path = tmp_path / "simulation_checkpoint_step-3.pt"
    dists = {"f": torch.randn(2, 2)}
    mesoscopic = {"stability_scale": torch.tensor([0.5, 0.7])}
    observables = {
        "density": torch.tensor([1.0, 2.0]),
        "time": torch.tensor(0.75, dtype=torch.float64),
        "dt": 0.25,
        "time_index": 3,
    }
    layout = _dd_layout(rank=1) if sharded else None
    save_simulation_checkpoint(
        path,
        Fields.ephemeral(dists=dists, mesoscopic=mesoscopic, observables=observables),
        states={},
        completed_sim_steps_global=3,
        segment_pred_length=10,
        total_pred_length=100,
        domain_decomposition=layout,
    )

    out = load_simulation_checkpoint(path, torch.device("cpu"))

    assert out["completed_sim_steps_global"] == 3
    assert out["states_schema_version"] == STATES_SCHEMA_VERSION
    assert torch.allclose(narrow(out["dists"]["f"], torch.Tensor), dists["f"])
    assert torch.allclose(
        narrow(out["mesoscopic"]["stability_scale"], torch.Tensor),
        mesoscopic["stability_scale"],
    )
    assert torch.allclose(
        narrow(out["observables"]["density"], torch.Tensor), observables["density"]
    )
    # The clock rides in the observables; there is no other copy to restore.
    assert narrow(out["observables"]["time"], torch.Tensor).item() == 0.75
    assert out["observables"]["dt"] == 0.25
    assert out["observables"]["time_index"] == 3
    assert out["states"] == {}
    if layout is not None:
        assert out["domain_decomposition"] == layout.to_checkpoint_dict()
        validate_checkpoint_domain_decomposition(out["domain_decomposition"], layout)


def test_the_nested_states_of_a_checkpoint_read_back_whole(tmp_path: Path) -> None:
    """Tensors at any depth, tuples, and entries holding `None` all survive."""
    path = tmp_path / "simulation_checkpoint_step-1.pt"
    states = {
        "components": {
            "forcing": {"carry": torch.arange(3.0), "history": [torch.ones(2), 4]},
            "policy": {"cfl": 0.4, "pair": (torch.zeros(1), "tag"), "unset": None},
        }
    }
    save_simulation_checkpoint(
        path,
        Fields.ephemeral(observables={"density": torch.ones(1)}),
        states=states,
        completed_sim_steps_global=1,
        segment_pred_length=1,
        total_pred_length=1,
    )

    out = load_simulation_checkpoint(path, torch.device("cpu"))["states"]["components"]

    assert torch.equal(out["forcing"]["carry"], torch.arange(3.0))
    assert torch.equal(out["forcing"]["history"][0], torch.ones(2))
    assert out["forcing"]["history"][1] == 4
    assert out["policy"]["cfl"] == 0.4
    assert isinstance(out["policy"]["pair"], tuple)
    assert out["policy"]["pair"][1] == "tag"
    assert out["policy"]["unset"] is None


def test_a_single_rank_run_does_not_see_the_files_of_a_multi_rank_one(
    tmp_path: Path,
) -> None:
    for name in ("step-2", "step-7_rank-0"):
        torch.save({}, tmp_path / f"simulation_checkpoint_{name}.pt")

    checkpoints = SimulationCheckpoints(tmp_path, rank=0, world_size=1)
    found = checkpoints.latest()
    assert found is not None
    assert found.name == "simulation_checkpoint_step-2.pt"
    assert checkpoints.cleanup() == [found]
    assert (tmp_path / "simulation_checkpoint_step-7_rank-0.pt").exists()


def test_a_checkpoint_refuses_a_section_no_resume_reads(tmp_path: Path) -> None:
    """The carrier's old `rollout` section is not something a resume puts back."""
    fields = Fields.ephemeral(observables={"density": torch.ones(1)})
    with pytest.raises(ValueError, match="not ones a resume reads"):
        save_simulation_checkpoint(
            tmp_path / "simulation_checkpoint_step-1.pt",
            fields,
            states={"rollout": {"time": 1.0}},
            completed_sim_steps_global=1,
            segment_pred_length=1,
            total_pred_length=1,
        )


def test_a_checkpoint_resumes_only_under_the_layout_it_was_written_for() -> None:
    saved = _dd_layout(rank=0, world_size=2).to_checkpoint_dict()

    with pytest.raises(
        ValueError, match="domain decomposition metadata does not match"
    ):
        validate_checkpoint_domain_decomposition(
            saved, _dd_layout(rank=0, world_size=4)
        )


def test_the_latest_checkpoint_of_a_rank_is_found_among_all_ranks(
    tmp_path: Path,
) -> None:
    for step, rank in ((1, 0), (5, 0), (5, 1), (9, 1)):
        torch.save(
            {"completed_sim_steps_global": step},
            tmp_path / f"simulation_checkpoint_step-{step}_rank-{rank}.pt",
        )

    latest_0 = SimulationCheckpoints(tmp_path, rank=0, world_size=2).latest()
    latest_1 = SimulationCheckpoints(tmp_path, rank=1, world_size=2).latest()

    assert latest_0 is not None
    assert latest_0.name == "simulation_checkpoint_step-5_rank-0.pt"
    assert latest_1 is not None
    assert latest_1.name == "simulation_checkpoint_step-9_rank-1.pt"


def test_the_checkpoint_path_carries_the_rank_only_in_a_multi_rank_run() -> None:
    one_rank = SimulationCheckpoints(Path("/tmp"), rank=0, world_size=1)
    assert one_rank.path(42).name == "simulation_checkpoint_step-42.pt"
    four_ranks = SimulationCheckpoints(Path("/tmp"), rank=1, world_size=4)
    assert four_ranks.path(42).name == "simulation_checkpoint_step-42_rank-1.pt"


def test_an_interrupted_rollout_checkpoints_at_its_global_step_in_the_checkpoint_dir(
    tmp_path: Path,
) -> None:
    checkpoint_dir = tmp_path / "dataset" / "sim_checkpoints"
    solver = fresh_solver_for(
        "testing/minimal", "case.discretization.spatial.grid=[4,4]"
    )
    solver.rollout_state = RolloutState.open(solver)
    solver.rollout_state.recorder.save_dir = checkpoint_dir.parent
    fields = Fields.ephemeral(
        dists={"F": torch.ones(1)},
        mesoscopic={"alpha": torch.ones(1)},
        observables={"density": torch.ones(1)},
    )

    solver.save_interrupted_checkpoint(
        fields,
        save_results=True,
        resume_completed_sim_steps=2,
        interrupted_step=3,
        pred_length=10,
        total_pred_length=20,
    )

    checkpoint = checkpoint_dir / "simulation_checkpoint_step-5.pt"
    assert checkpoint.exists()
    payload = load_simulation_checkpoint(str(checkpoint), torch.device("cpu"))
    assert payload["completed_sim_steps_global"] == 5
    # A run's own bookkeeping is not what a resume puts back.
    assert "rollout" not in payload["states"]


def test_a_control_requested_checkpoint_is_written_at_the_global_step(
    tmp_path: Path,
) -> None:
    checkpoint_dir = tmp_path / "sim_checkpoints"
    solver = fresh_solver_for(
        "testing/minimal", "case.discretization.spatial.grid=[4,4]"
    )
    solver.rollout_state = RolloutState.open(solver)
    solver.rollout_state.recorder.save_dir = checkpoint_dir.parent
    fields = Fields.ephemeral(
        dists={"F": torch.ones(1, 9, 2, 2)},
        observables={"density": torch.ones(1, 1, 2, 2)},
    )

    save_control_requested_simulation_checkpoint(
        solver,
        fields,
        label="milestone",
        save_results=True,
        accepted_step=4,
        pred_length=10,
        total_pred_length=100,
        resume_completed_sim_steps=6,
        record_length=10,
    )

    checkpoint = checkpoint_dir / "simulation_checkpoint_step-10.pt"
    assert checkpoint.is_file()
    payload = load_simulation_checkpoint(str(checkpoint), torch.device("cpu"))
    assert payload["completed_sim_steps_global"] == 10
    assert payload["total_pred_length"] == 100


def test_cleanup_removes_every_checkpoint_of_a_single_rank_run(tmp_path: Path) -> None:
    for step in (500, 1200, 1800):
        torch.save(
            {"completed_sim_steps_global": step},
            tmp_path / f"simulation_checkpoint_step-{step}.pt",
        )
    keeper = tmp_path / "D2Q9_shape-64-64_T-2000_H-abc123.h5"
    keeper.write_bytes(b"data")

    removed = SimulationCheckpoints(tmp_path, rank=0, world_size=1).cleanup()

    assert len(removed) == 3
    assert not any(tmp_path.glob("simulation_checkpoint_step-*.pt"))
    assert keeper.exists()


def test_cleanup_of_a_multi_rank_run_removes_only_the_requested_ranks(
    tmp_path: Path,
) -> None:
    for step, rank in ((100, 0), (200, 0), (100, 1), (200, 1)):
        torch.save(
            {"completed_sim_steps_global": step},
            tmp_path / f"simulation_checkpoint_step-{step}_rank-{rank}.pt",
        )

    removed = SimulationCheckpoints(tmp_path, rank=0, world_size=2).cleanup()

    assert len(removed) == 2
    assert not list(tmp_path.glob("*_rank-0.pt"))
    assert len(list(tmp_path.glob("*_rank-1.pt"))) == 2


@pytest.mark.parametrize("exists", [True, False], ids=["empty dir", "missing dir"])
def test_cleanup_with_nothing_to_remove_is_a_no_op(
    tmp_path: Path, exists: bool
) -> None:
    directory = tmp_path / "checkpoints"
    if exists:
        directory.mkdir()

    assert SimulationCheckpoints(directory, rank=0, world_size=1).cleanup() == []


def test_a_checkpoint_from_an_older_schema_is_refused(tmp_path: Path) -> None:
    """
    A payload this build did not write is refused, not read.

    The sections changed: an older payload has no `components`, so every class that
    carries state across steps (the forcing law's carry, an equilibrium's warm start,
    the adapted CFL) would resume from nothing. The version was stamped but never
    checked, which is what made that silent.
    """
    path = tmp_path / "simulation_checkpoint_step-1.pt"
    torch.save(
        {
            "dists": {},
            "mesoscopic": {},
            "observables": {},
            "states": {},
            "states_schema_version": STATES_SCHEMA_VERSION - 1,
            "completed_sim_steps_global": 1,
            "segment_pred_length": 1,
            "total_pred_length": 1,
            "domain_decomposition": None,
            "units_signature": None,
        },
        path,
    )

    with pytest.raises(ValueError, match="states_schema_version"):
        load_simulation_checkpoint(path, torch.device("cpu"))
