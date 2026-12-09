# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A surrogate steps through the recorded frames of a rollout that is thinned or adaptive.

One step of a network surrogate is one recorded frame, and the frames are not one solver
step apart when the rollout is thinned (``io.save_every_n``) or takes a step of its own at
each frame. The dataset carries the clock of each frame of a sample's horizon
(``horizon_time``, ``horizon_index``), the surrogate steps the clock by what the tables
give, the training plan counts the steps between targets in frames, and the network can
read the Courant number of its step. The tests read each of these on a rollout thinned by
3, where a step is 3 solver steps.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from neurde.data.sample import steps_to_targets
from tests.support.training import accumulate_gradients, trainer_for

SMALL = (
    "++surrogate.n_modes=2",
    "++surrogate.hidden_channels=4",
    "++surrogate.n_layers=1",
)
EVERY = 3


def thinned(tmp_path: Path, *overrides: str):  # noqa: ANN202
    """The trainer, network and first batch of an FNO on a rollout thinned by 3."""
    trainer, net = trainer_for(
        "testing/minimal_compressible",
        "surrogate=fno",
        *SMALL,
        *overrides,
        task="train_surrogate",
        tmp_path=tmp_path,
        rollout_io={"save_every_n": EVERY},
        batch_size=2,
        steps=60,
    )
    return trainer, net, next(iter(trainer.train_loader)).to(trainer.device)


def test_a_sample_holds_the_clock_of_its_frames(tmp_path: Path) -> None:
    _, _, sample = thinned(tmp_path)
    observables = sample.input.observables
    index = observables["horizon_index"]
    time = observables["horizon_time"]
    assert index.shape == time.shape == (2, 2)
    assert torch.equal(index[:, 0], observables["time_index"].reshape(-1))
    assert torch.equal(index[:, 1], sample.target.observables["time_index"].reshape(2))
    # The unit system is the lattice's, so the time of a frame is its step count.
    assert torch.equal(time.long(), index)


def test_the_steps_to_a_target_are_frames_not_solver_steps(tmp_path: Path) -> None:
    _, _, sample = thinned(tmp_path)
    solver_steps = (
        sample.target.observables["time_index"][0, 0]
        - sample.input.observables["time_index"][0]
    )
    assert solver_steps.item() == EVERY
    assert steps_to_targets(
        sample.input.observables, sample.target.observables
    ).tolist() == [1]


def test_a_thinned_rollout_trains_in_one_consecutive_step(tmp_path: Path) -> None:
    trainer, net, sample = thinned(tmp_path)
    net.zero_grad()
    loss = accumulate_gradients(trainer, net, sample)
    assert loss == loss
    assert trainer.accumulation.consecutive_map == [(True, 1)]
    assert any(p.grad is not None for p in net.parameters())


def test_a_step_moves_the_clock_to_the_next_frame(tmp_path: Path) -> None:
    _, net, sample = thinned(tmp_path)
    fields = sample.live_input(net)
    net(fields, pred_length=1, record_forecast=True)
    predicted = fields.observables["time_index"].reshape(-1)
    assert torch.equal(predicted, sample.target.observables["time_index"].reshape(-1))
    assert torch.equal(
        fields.observables["time"].reshape(-1),
        sample.target.observables["time"].reshape(-1),
    )


@pytest.mark.parametrize(
    ("overrides", "channels"),
    [
        ((), 0),
        (("++surrogate.time_conditioning=channel",), 1),
    ],
    ids=["unconditioned", "conditioned"],
)
def test_the_network_reads_the_time_of_its_step_as_a_channel(
    tmp_path: Path, overrides: tuple[str, ...], channels: int
) -> None:
    _, net, sample = thinned(tmp_path, *overrides)
    solver = net.module if hasattr(net, "module") else net
    solver = getattr(solver, "solver", solver)
    assert solver.network.in_channels == solver.channels + channels


def test_a_rollout_follows_the_frames_of_the_horizon(tmp_path: Path) -> None:
    _, net, sample = thinned(tmp_path, "++task.train.dataset.pred_length=3")
    target = sample.target.observables["time_index"]
    assert target.shape[-1] == 3
    spaces = sample.input.observables["horizon_index"].diff(dim=1)
    assert spaces.shape == (2, 3)

    fields = sample.live_input(net)
    net(fields, pred_length=3, record_forecast=True)

    assert torch.equal(fields.observables["time_index"], target)


def test_the_courant_number_is_the_time_of_the_step_in_cells(tmp_path: Path) -> None:
    _, net, sample = thinned(tmp_path)
    solver = net.module if hasattr(net, "module") else net
    solver = getattr(solver, "solver", solver)
    fields = sample.live_input(net)
    interval = sample.input.observables["horizon_time"].diff(dim=1)[:, 0]
    expected = interval * solver.lattice.reference_sound_speed / solver.context.grid.dx
    assert torch.allclose(
        solver.courant(fields, batch=2).reshape(-1).to(expected.dtype), expected
    )


def test_a_tendency_step_is_proportional_to_its_time(tmp_path: Path) -> None:
    _, net, sample = thinned(tmp_path, "++surrogate.output=tendency")
    names = ("density",)

    def moved(scale: float) -> torch.Tensor:
        fields = sample.live_input(net)
        fields.observables["horizon_time"] = (
            sample.input.observables["horizon_time"] * scale
        )
        before = {n: fields.observables[n].clone() for n in names}
        net(fields, pred_length=1)
        return torch.cat([(fields.observables[n] - before[n]).flatten() for n in names])

    with torch.no_grad():
        once, twice = moved(1.0), moved(2.0)
    assert once.abs().max() > 0
    assert torch.allclose(twice, 2 * once, rtol=1e-4, atol=1e-7)


def test_a_fixed_time_step_replaces_the_horizon(tmp_path: Path) -> None:
    _, net, sample = thinned(tmp_path, "++surrogate.time_step=0.5")
    fields = sample.live_input(net)
    start = fields.observables["time"].clone()
    net(fields, pred_length=1)
    assert torch.allclose(
        fields.observables["time"].reshape(-1), start.reshape(-1) + 0.5
    )


@pytest.mark.parametrize(
    ("overrides", "plan"),
    [
        (("++task.train.dataset.pred_length=3",), [(True, 3)]),
        (
            ("++task.train.dataset.pred_length=4", "++task.train.dataset.n_targets=2"),
            [(False, 2)],
        ),
        (
            (
                "++task.train.dataset.pred_length=4",
                "++task.train.dataset.n_targets=2",
                "++surrogate.output=tendency",
                "++surrogate.time_conditioning=channel",
            ),
            [(False, 2)],
        ),
    ],
    ids=["rollout", "spaced-targets", "spaced-targets-in-tendency-form"],
)
def test_a_thinned_rollout_trains_over_several_frames(
    tmp_path: Path, overrides: tuple[str, ...], plan: list[tuple[bool, int]]
) -> None:
    trainer, net, sample = thinned(tmp_path, *overrides)
    net.zero_grad()
    loss = accumulate_gradients(trainer, net, sample)
    assert loss == loss
    assert trainer.accumulation.consecutive_map == plan
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())


def test_the_log_channel_reads_the_base_two_logarithm_of_the_courant_number(
    tmp_path: Path,
) -> None:
    """``log_channel`` puts ``log2(Co)`` where ``channel`` puts ``Co``, in the last
    input channel."""
    seen: dict[str, torch.Tensor] = {}
    courant: dict[str, torch.Tensor] = {}
    for kind in ("channel", "log_channel"):
        _, net, sample = thinned(
            tmp_path / kind, f"++surrogate.time_conditioning={kind}"
        )
        net.network.register_forward_hook(
            lambda _module, inputs, _out, kind=kind: seen.__setitem__(kind, inputs[0])
        )
        fields = sample.live_input(net)
        courant[kind] = net.courant(fields, batch=2)
        net.predict(fields)

    assert torch.allclose(
        seen["channel"][:, -1, 0, 0], courant["channel"].reshape(-1).float()
    )
    assert torch.allclose(
        seen["log_channel"][:, -1, 0, 0],
        torch.log2(courant["log_channel"]).reshape(-1).float(),
    )
