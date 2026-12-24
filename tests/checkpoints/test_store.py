# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Checkpoint files and stores: `neurde/checkpoints/store.py` and
`neurde/checkpoints/component.py`.

What a checkpoint directory holds (configs, stepped files, the stable optimal alias),
which files a save deletes, how the newest one is found, and that a save then a load puts
the weights back, on real modules and real trainers' models.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml
from neurde.checkpoints.files import STABLE_OPTIMAL_ALIAS
from neurde.checkpoints.interface import INTERFACE_KEY, CheckpointInterfaceError
from neurde.checkpoints.store import CheckpointStore, read_checkpoint
from neurde.equilibrium_closures.learned.equilibrium import LearnedEquilibrium
from neurde.logging import NeurdeProcessLog
from neurde.simulation.access import solver_of
from neurde.solver.compile import apply_model_compile
from neurde.solver.lbm.solver import LBMSolver
from neurde.training.resume import capture_rng_state, restore_rng_state
from tests.support import compose_case
from tests.support.assertions import narrow, present
from tests.support.cases import train_task
from tests.support.solvers import learned_equilibrium_for
from tests.support.training import trainer_for


class _Unlisted:
    """An object that no checkpoint holds, so the tensors-only load must refuse it."""


def _names(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.glob("*_save-*.pt"))


# ---- the files a save leaves ---------------------------------------------------------


def test_empty_tag_latest_checkpoint_is_discovered(tmp_path: Path) -> None:
    """Hydra training saves with ``tag=''``; the latest file is found under it."""
    store = CheckpointStore(tmp_path / "train", tag="")
    store.save(3, False, epoch=torch.tensor(1))

    loaded = store.load(is_optimal=False)

    assert loaded is not None
    assert "epoch" in loaded


def test_optimal_save_writes_stable_alias_to_the_newest_step(tmp_path: Path) -> None:
    """The alias resolves to the newest optimal step, whether it is a link or a copy."""
    directory = tmp_path / "checkpoints"
    store = CheckpointStore(directory)
    store.save(7, True, step_marker=torch.tensor(7))
    store.save(11, True, step_marker=torch.tensor(11))

    alias = directory / STABLE_OPTIMAL_ALIAS

    assert (directory / "_save-optimal_step-11.pt").is_file()
    assert torch.load(alias, weights_only=False)["step_marker"] == 11


def test_an_optimal_save_is_also_the_latest(tmp_path: Path) -> None:
    """The best step is the newest one too: a save that improves does not skip the
    rotating latest, and each kind keeps only its newest file."""
    directory = tmp_path / "checkpoints"
    store = CheckpointStore(directory)
    store.save(1, True, w=torch.tensor(1))
    store.save(2, True, w=torch.tensor(2))
    store.save(3, False, w=torch.tensor(3))

    assert _names(directory) == ["_save-latest_step-3.pt", "_save-optimal_step-2.pt"]
    assert torch.load(directory / "_save-optimal_step-2.pt", weights_only=False)[
        "w"
    ] == torch.tensor(2)


def test_the_alias_survives_the_deletion_of_the_optimal_file_it_replaced(
    tmp_path: Path,
) -> None:
    store = CheckpointStore(tmp_path)
    store.save(1, True, marker=1)
    store.save(2, True, marker=2)

    assert (
        torch.load(tmp_path / STABLE_OPTIMAL_ALIAS, weights_only=False)["marker"] == 2
    )


def test_a_save_writes_the_state_of_what_it_is_given(tmp_path: Path) -> None:
    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    store = CheckpointStore(tmp_path)
    store.save(1, False, model, optimizer, scheduler, marker=5)

    payload = torch.load(tmp_path / "_save-latest_step-1.pt", weights_only=False)

    assert set(payload) == {"marker", "model", "optimizer", "lr_scheduler"}


@pytest.mark.parametrize(
    ("with_model", "with_lattice", "with_train"),
    [
        pytest.param(True, True, True, id="all-three"),
        pytest.param(True, True, False, id="no-train-config"),
        pytest.param(False, False, True, id="only-train-config"),
    ],
)
def test_each_config_file_is_written_only_when_its_config_is_given(
    tmp_path: Path, with_model: bool, with_lattice: bool, with_train: bool
) -> None:
    """The three config files are independent: a run with no training context (eval)
    writes no ``train_config.yaml``."""
    run_cfg = compose_case("testing/minimal", task="train_closure")
    CheckpointStore(
        tmp_path,
        "tag",
        model_config=present(run_cfg.equilibrium_closures)["F"] if with_model else None,
        lattice_config=run_cfg.simulation.lattice if with_lattice else None,
        train_config=train_task(run_cfg).train if with_train else None,
    )

    config_dir = tmp_path / "configs" / "tag"

    assert (config_dir / "model_config.yaml").exists() is with_model
    assert (config_dir / "lattice_config.yaml").exists() is with_lattice
    assert (config_dir / "train_config.yaml").exists() is with_train


def test_train_config_yaml_holds_the_trained_optimizer(tmp_path: Path) -> None:
    run_cfg = compose_case("testing/minimal", task="train_closure")
    CheckpointStore(tmp_path, "tag", train_config=train_task(run_cfg).train)

    written = yaml.safe_load(
        (tmp_path / "configs" / "tag" / "train_config.yaml").read_text()
    )

    assert written["optimizer"]["lr"] == train_task(run_cfg).train.optimizer.lr
    assert written["scheduler"]["type"] == train_task(run_cfg).train.scheduler.type


def test_the_runs_of_one_tag_share_a_config_directory(
    tmp_path: Path,
) -> None:
    run_cfg = compose_case("testing/minimal", task="train_closure")
    for seed in (3, 4):
        CheckpointStore(
            tmp_path / "run", f"F_seed-{seed}", train_config=train_task(run_cfg).train
        )

    assert (tmp_path / "run" / "configs" / "F" / "train_config.yaml").exists()
    assert sorted(path.name for path in (tmp_path / "run" / "configs").iterdir()) == [
        "F"
    ]


def test_a_seed_in_the_directory_does_not_move_the_config_directory(
    tmp_path: Path,
) -> None:
    run_cfg = compose_case("testing/minimal", task="train_closure")
    directory = tmp_path / "study_seed_sweep" / "run"
    CheckpointStore(directory, "F", train_config=train_task(run_cfg).train)

    assert (directory / "configs" / "F" / "train_config.yaml").exists()
    assert not (tmp_path / "study").exists()


# ---- which files a save deletes ------------------------------------------------------


def test_a_milestone_is_kept_while_the_latest_checkpoints_replace_each_other(
    tmp_path: Path,
) -> None:
    store = CheckpointStore(tmp_path)
    store.save_milestone(2, marker=torch.tensor(1))
    store.save(3, False, marker=torch.tensor(2))
    store.save(4, False, marker=torch.tensor(3))

    assert _names(tmp_path) == ["_save-latest_step-4.pt", "_save-milestone_step-2.pt"]


def test_a_store_that_keeps_its_predecessors_replaces_none_of_them(
    tmp_path: Path,
) -> None:
    store = CheckpointStore(tmp_path, keep=True)
    store.save(3, True, marker=torch.tensor(1))
    store.save(4, True, marker=torch.tensor(2))

    assert _names(tmp_path) == [
        "_save-latest_step-3.pt",
        "_save-latest_step-4.pt",
        "_save-optimal_step-3.pt",
        "_save-optimal_step-4.pt",
    ]


def test_a_second_store_removes_the_files_of_the_first(tmp_path: Path) -> None:
    """
    A resumed run builds a new store.

    It deletes the files of the run before it.
    """
    CheckpointStore(tmp_path).save(5, True, marker=1)
    CheckpointStore(tmp_path).save(6, False, marker=2)

    assert _names(tmp_path) == ["_save-latest_step-6.pt", "_save-optimal_step-5.pt"]


def test_a_save_leaves_the_files_of_another_tag_and_the_milestones(
    tmp_path: Path,
) -> None:
    CheckpointStore(tmp_path, "G").save(5, True, marker=1)
    CheckpointStore(tmp_path, "F").save_milestone(4, marker=2)
    CheckpointStore(tmp_path, "F").save(5, True, marker=3)

    CheckpointStore(tmp_path, "F").save(6, True, marker=4)

    assert _names(tmp_path) == [
        "F_save-latest_step-6.pt",
        "F_save-milestone_step-4.pt",
        "F_save-optimal_step-6.pt",
        "G_save-latest_step-5.pt",
        "G_save-optimal_step-5.pt",
    ]


def test_a_second_store_that_keeps_files_removes_none(tmp_path: Path) -> None:
    CheckpointStore(tmp_path).save(5, True, marker=1)

    CheckpointStore(tmp_path, keep=True).save(6, True, marker=2)

    assert len(_names(tmp_path)) == 4


def test_a_milestone_deletes_nothing(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path)
    store.save(1, True, marker=1)

    path = store.save_milestone(2, marker=2)

    assert path.name == "_save-milestone_step-2.pt"
    assert len(_names(tmp_path)) == 3


def test_a_milestone_carries_the_interface_of_its_component(tmp_path: Path) -> None:
    interface = {"component": "F", "model": {}, "lattice": {}}
    store = CheckpointStore(tmp_path, interface=interface)

    path = store.save_milestone(3, marker=1)

    assert torch.load(path, weights_only=False) == {
        "marker": 1,
        INTERFACE_KEY: interface,
    }


# ---- finding the newest checkpoint ---------------------------------------------------


def test_resume_path_prefers_highest_step(tmp_path: Path) -> None:
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    torch.save(
        {"model": {"w": torch.tensor(1.0)}}, train_dir / "_save-milestone_step-4000.pt"
    )
    latest = train_dir / "_save-latest_step-5500.pt"
    torch.save({"model": {"w": torch.tensor(2.0)}}, latest)

    assert CheckpointStore(train_dir).resume_path() == latest


def test_resume_path_skips_trainer_only_higher_step(tmp_path: Path) -> None:
    """A trainer-only save (optimizer, counters, no weights) is not a source of model
    weights, however new."""
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    with_model = train_dir / "_save-latest_step-100.pt"
    torch.save({"model": {"w": torch.tensor(1.0)}}, with_model)
    torch.save(
        {"optimizer": {}, "global_step": 200}, train_dir / "_save-latest_step-200.pt"
    )

    assert CheckpointStore(train_dir).resume_path() == with_model


def test_resume_path_falls_back_to_the_newest_file_when_none_holds_a_model(
    tmp_path: Path,
) -> None:
    torch.save({"global_step": 1}, tmp_path / "_save-latest_step-1.pt")
    newest = tmp_path / "_save-latest_step-2.pt"
    torch.save({"global_step": 2}, newest)

    assert CheckpointStore(tmp_path).resume_path() == newest


def test_resume_path_of_a_directory_without_files_is_none(tmp_path: Path) -> None:
    assert CheckpointStore(tmp_path / "none").resume_path() is None
    assert CheckpointStore(tmp_path).resume_path(tmp_path / "other") is None


def test_resume_path_searches_the_directory_it_is_given(tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    torch.save({"model": {}}, other / "_save-latest_step-3.pt")

    assert CheckpointStore(tmp_path / "own").resume_path(other) == (
        other / "_save-latest_step-3.pt"
    )


def test_holds_model_is_false_for_an_unreadable_file(tmp_path: Path) -> None:
    broken = tmp_path / "broken.pt"
    broken.write_bytes(b"not a checkpoint")
    store = CheckpointStore(tmp_path)

    assert store.holds_model(broken) is False


def test_a_load_takes_the_newest_checkpoint_of_its_own_tag(tmp_path: Path) -> None:
    for tag, step in (("F", 5), ("G", 9), ("F", 7)):
        CheckpointStore(tmp_path, tag, keep=True).save(step, False, marker=step)

    loaded = CheckpointStore(tmp_path, "F").load(is_optimal=False)

    assert loaded == {"marker": 7}


def test_a_load_can_name_another_tag_and_directory(tmp_path: Path) -> None:
    CheckpointStore(tmp_path / "saved", "G").save(2, True, marker=2)

    loaded = CheckpointStore(tmp_path / "own", "F").load(
        directory=tmp_path / "saved", tag="G"
    )

    assert loaded == {"marker": 2}


# ---- loading ------------------------------------------------------------------------


def test_a_load_without_a_file_is_none_unless_one_is_expected(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path)

    assert store.load() is None
    with pytest.raises(FileNotFoundError):
        store.load(expect_checkpoint=True)


def test_a_load_of_a_missing_path_raises(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="Cannot find path"):
        CheckpointStore(tmp_path).load(path=tmp_path / "none.pt")


def test_a_load_restores_what_it_is_given_and_returns_the_rest(tmp_path: Path) -> None:
    saved = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(saved.parameters(), lr=0.25)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    store = CheckpointStore(tmp_path)
    store.save(4, True, saved, optimizer, scheduler, global_step=9)

    target = nn.Linear(2, 1)
    fresh = torch.optim.SGD(target.parameters(), lr=1.0)
    rest = store.load(
        target,
        fresh,
        torch.optim.lr_scheduler.StepLR(fresh, step_size=1),
        device=torch.device("cpu"),
    )

    assert rest == {"global_step": 9}
    torch.testing.assert_close(target.weight, saved.weight)
    assert fresh.param_groups[0]["lr"] == 0.25


def test_a_load_without_a_model_leaves_the_model_entry_in_what_it_returns(
    tmp_path: Path,
) -> None:
    store = CheckpointStore(tmp_path)
    store.save(1, True, nn.Linear(2, 1))

    rest = store.load()

    assert rest is not None
    assert "model" in rest


def test_load_tolerates_a_checkpoint_without_a_model_key(tmp_path: Path) -> None:
    """Resuming from a trainer-only checkpoint hands back its counters and leaves the
    weights alone."""
    path = tmp_path / "trainer_only.pt"
    torch.save({"optimizer": {}, "global_step": 3}, path)

    remaining = CheckpointStore(tmp_path).load(nn.Linear(2, 1), path=path, strict=True)

    assert remaining is not None
    assert remaining["global_step"] == 3


def test_load_optimal_by_explicit_path(tmp_path: Path) -> None:
    saved = nn.Linear(2, 1)
    with torch.no_grad():
        saved.weight.fill_(3.5)
        saved.bias.fill_(-1.0)
    path = tmp_path / "_save-optimal_step-700.pt"
    torch.save({"model": saved.state_dict()}, path)

    target = nn.Linear(2, 1)
    result = CheckpointStore(tmp_path).load(
        model=target, path=str(path), device=torch.device("cpu"), is_optimal=True
    )

    assert result is not None
    torch.testing.assert_close(target.weight, saved.weight)
    torch.testing.assert_close(target.bias, saved.bias)


def test_a_load_into_a_model_checks_the_interface_of_the_file(tmp_path: Path) -> None:
    written = {"component": "F", "model": {"activation": "relu"}, "lattice": {}}
    expected = {"component": "F", "model": {"activation": "tanh"}, "lattice": {}}
    CheckpointStore(tmp_path, interface=written).save(1, True, nn.Linear(2, 1))
    reader = CheckpointStore(tmp_path, interface=expected)

    with pytest.raises(CheckpointInterfaceError, match="activation"):
        reader.load(nn.Linear(2, 1))
    assert reader.load() is not None


# ---- a file that fits the model ------------------------------------------------------


def _two_layers() -> nn.Sequential:
    return nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 1))


def test_a_file_with_no_key_of_the_model_is_refused_and_leaves_the_model_alone(
    tmp_path: Path,
) -> None:
    """
    A file of a larger model holds its weights under the keys of that model (``solver.*``)
    and shares none with a component.

    The load raises, and the component keeps the weights it had.
    """
    wrapper = nn.ModuleDict({"solver": _two_layers()})
    CheckpointStore(tmp_path).save(1, False, wrapper)
    model = _two_layers()
    before = {name: value.clone() for name, value in model.state_dict().items()}

    with pytest.raises(ValueError, match=r"holds no weight of this model") as raised:
        CheckpointStore(tmp_path).load(model, is_optimal=False)

    assert "solver.0.weight" in str(raised.value)
    assert "0.weight" in str(raised.value)
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])


def test_a_file_with_some_keys_of_the_model_loads_them_and_leaves_the_rest(
    tmp_path: Path,
) -> None:
    """A component saved before a layer was added still loads: only a total miss raises."""
    saved = nn.Linear(2, 3)
    torch.save(
        {"model": {f"0.{name}": value for name, value in saved.state_dict().items()}},
        tmp_path / "_save-latest_step-1.pt",
    )
    first, second = nn.Linear(2, 3), nn.Linear(3, 1)
    untouched = second.weight.detach().clone()

    CheckpointStore(tmp_path).load(nn.Sequential(first, second), is_optimal=False)

    assert torch.equal(first.weight, saved.weight)
    assert torch.equal(second.weight, untouched)


def test_a_model_without_weights_loads_any_file(tmp_path: Path) -> None:
    CheckpointStore(tmp_path).save(1, False, _two_layers())

    loaded = CheckpointStore(tmp_path).load(nn.Identity(), is_optimal=False)

    assert loaded is not None


# ---- compiled models read plain checkpoints, and the other way round -----------------


def _learned_weights(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name.replace("._orig_mod", ""): value.detach().clone()
        for name, value in model.state_dict().items()
        if name.startswith("method.")
    }


@pytest.mark.compile
@pytest.mark.parametrize(
    ("saved_compiled", "loaded_compiled"),
    [
        pytest.param(False, True, id="plain-into-compiled"),
        pytest.param(True, False, id="compiled-into-plain"),
        pytest.param(False, False, id="plain-into-plain"),
    ],
)
def test_checkpoint_load_recovers_learned_weights_whatever_the_compile_state(
    tmp_path: Path, saved_compiled: bool, loaded_compiled: bool
) -> None:
    """``torch.compile`` renames the learned equilibrium's parameters; a checkpoint from
    either compile state still lands on the learned MLP (and does not leave it at its
    random initialisation)."""
    source = learned_equilibrium_for("testing/minimal", population="F")
    if saved_compiled:
        apply_model_compile(source, logger=NeurdeProcessLog.null("tests"))
    target = learned_equilibrium_for("testing/minimal", population="F")
    if loaded_compiled:
        apply_model_compile(target, logger=NeurdeProcessLog.null("tests"))
    expected = _learned_weights(source)
    assert any(
        not torch.equal(expected[name], value)
        for name, value in _learned_weights(target).items()
    )
    store = CheckpointStore(tmp_path)
    store.save(1, True, source)

    store.load(target, strict=False)

    for name, value in _learned_weights(target).items():
        torch.testing.assert_close(value, expected[name])


# ---- a trainer's model saves and loads through its store ---------------------------


def _shift(module: torch.nn.Module, by: float) -> None:
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.add_(by)


def test_a_solver_saves_and_restores_its_learned_components_with_itself(
    tmp_path: Path,
) -> None:
    """The solver's ``checkpoints`` writes each learned component's own file, and a load
    of the latest restores each from its latest file, not its optimal one."""
    _, model = trainer_for("testing/minimal", task="train_solver", tmp_path=tmp_path)
    solver = narrow(solver_of(model), LBMSolver)
    equilibrium = narrow(solver.equilibria["F"], LearnedEquilibrium)
    optimal = {k: v.clone() for k, v in equilibrium.state_dict().items()}
    solver.checkpoints.save(3, is_optimal=True)
    _shift(equilibrium, 1.0)
    latest = {k: v.clone() for k, v in equilibrium.state_dict().items()}
    solver.checkpoints.save(4, is_optimal=False)
    assert equilibrium.checkpoints.store is not None
    assert any(equilibrium.checkpoints.store.directory.glob("*latest*.pt"))
    _shift(equilibrium, 1.0)

    solver.checkpoints.load_latest(expect_checkpoint=True)

    for name, value in latest.items():
        torch.testing.assert_close(equilibrium.state_dict()[name], value)
    assert any(
        not torch.equal(equilibrium.state_dict()[name], value)
        for name, value in optimal.items()
    )


def test_a_solver_that_only_saved_latest_resumes_from_it(tmp_path: Path) -> None:
    """The solver's own file is found, so its components are expected to have files
    from the same save: a latest-only run has no optimal ones."""
    _, model = trainer_for("testing/minimal", task="train_solver", tmp_path=tmp_path)
    solver = narrow(solver_of(model), LBMSolver)
    equilibrium = narrow(solver.equilibria["F"], LearnedEquilibrium)
    saved = {k: v.clone() for k, v in equilibrium.state_dict().items()}
    solver.checkpoints.save(2, is_optimal=False)
    _shift(equilibrium, 1.0)

    solver.checkpoints.load_latest(expect_checkpoint=True)

    for name, value in saved.items():
        torch.testing.assert_close(equilibrium.state_dict()[name], value)


def test_a_component_without_a_checkpoint_directory_keeps_no_files() -> None:
    equilibrium = learned_equilibrium_for("testing/minimal", population="F")

    equilibrium.checkpoints.save(1, is_optimal=False)

    assert equilibrium.checkpoints.load_latest() is None
    assert equilibrium.checkpoints.load_optimal(expect_checkpoint=True) is None


def test_a_load_that_is_given_the_payload_does_not_read_the_file(
    tmp_path: Path,
) -> None:
    """The file named by *path* is unreadable here, so only the payload can restore."""
    source = nn.Linear(2, 2)
    store = CheckpointStore(tmp_path / "saved", tag="t")
    store.save(1, is_optimal=True, model=source)
    saved = store.directory / STABLE_OPTIMAL_ALIAS
    payload = read_checkpoint(saved)
    broken = tmp_path / "broken.pt"
    broken.write_bytes(b"not a checkpoint")
    target = nn.Linear(2, 2)

    store.load(model=target, path=broken, payload=payload)

    for name, value in source.state_dict().items():
        torch.testing.assert_close(target.state_dict()[name], value)


def test_a_payload_without_its_path_is_refused(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path, tag="t")

    with pytest.raises(ValueError, match="give the path"):
        store.load(model=nn.Linear(2, 2), payload={"model": {}})


# ---- a checkpoint is read without unpickling arbitrary objects -------------------------


def test_a_bundle_with_random_state_reads_back(tmp_path: Path) -> None:
    """The NumPy state of a trainer bundle is on the allowlist, and it restores."""
    np.random.seed(7)
    state = capture_rng_state()
    path = tmp_path / "bundle.pt"
    torch.save({"model": {"w": torch.ones(2)}, "rng_state": state}, path)
    expected = np.random.random(3)

    read = read_checkpoint(path)
    np.random.seed(0)
    restore_rng_state(read["rng_state"])

    assert np.random.random(3).tolist() == expected.tolist()
    torch.testing.assert_close(read["model"]["w"], torch.ones(2))


def test_a_file_that_pickles_an_arbitrary_object_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "bundle.pt"
    torch.save({"model": {}, "extra": _Unlisted()}, path)

    with pytest.raises(pickle.UnpicklingError, match="Unsupported global"):
        read_checkpoint(path)
