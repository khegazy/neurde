# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The formulation that every network surrogate shares
(`neurde/solver/surrogate/network.py`): what the network reads, whether it predicts the
next state or a correction, and how the output is read back.

The tests run on a probe in place of the network, so they hold for each architecture
alike.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from neurde.config.components.surrogate import (
    BlockCNNSurrogateModelConfig,
    FNOSurrogateModelConfig,
)
from neurde.fields import Fields, FieldValue
from neurde.solver.surrogate.network import NetworkSurrogate
from pydantic import ValidationError
from tests.support.assertions import narrow
from tests.support.solvers import surrogate_for

CASE = "testing/minimal_compressible"
PHYSICS_SCALE = 0.1 / 3**0.5
"""``Ma * c_s`` of a Mach 0.1 flow on D2Q9, in lattice units."""

OBSERVABLES = ("++surrogate.observables=[density,velocity]", "++surrogate.dists=[]")
POPULATIONS = ("++surrogate.dists=[F]", "++surrogate.observables=[]")
ARCHITECTURES = pytest.mark.parametrize(
    ("model", "state"),
    [("fno", OBSERVABLES), ("block_cnn", POPULATIONS)],
    ids=["fno", "block_cnn"],
)


class _Probe(torch.nn.Module):
    """A stand-in network that records what it is given and answers *answer*."""

    def __init__(self, answer: float, out_channels: int) -> None:
        super().__init__()
        self.answer = answer
        self.out_channels = out_channels
        self.seen: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen = x
        return torch.full_like(x[:, : self.out_channels], self.answer)


def _surrogate(
    model: str, *overrides: str, answer: float = 0.0
) -> tuple[NetworkSurrogate, _Probe]:
    """A built surrogate whose network is a probe, and the probe."""
    solver = surrogate_for(
        CASE, "++surrogate.use_periodic_bc=false", *overrides, model=model
    )
    solver = narrow(solver, NetworkSurrogate)
    probe = _Probe(answer, sum(solver.output_channels))
    solver.register_module("network", probe)
    return solver, probe


def _carrier(solver: NetworkSurrogate, **frames: torch.Tensor) -> Fields:
    """A carrier of *solver* that holds *frames*, by label, in the right partitions."""
    numeric = solver.numeric
    dists = {k: numeric.tensor(v) for k, v in frames.items() if k.split("_")[0] == "F"}
    observables: dict[str, FieldValue] = {
        k: numeric.tensor(v) for k, v in frames.items() if k.split("_")[0] != "F"
    }
    observables |= {"time_index": 0, "dt": 1.0, "time": numeric.tensor(0.0)}
    return solver.make_fields(dists=dists, observables=observables)


def _state(solver: NetworkSurrogate) -> dict[str, torch.Tensor]:
    """A random current frame of every field that *solver* reads."""
    return {
        name: torch.rand(1, channels, 6, 6) / 9 + 1 / 9
        for _, name, channels in solver.state
    }


@ARCHITECTURES
def test_a_direct_network_predicts_the_next_state_itself(
    model: str, state: tuple[str, ...]
) -> None:
    solver, _ = _surrogate(model, *state, "++surrogate.output=direct", answer=0.25)
    frame = _state(solver)

    out = solver.predict(_carrier(solver, **frame))

    for partition, name in solver.output_keys:
        assert torch.all(getattr(out, partition)[name] == 0.25)


@ARCHITECTURES
def test_a_residual_network_predicts_a_correction_to_the_current_state(
    model: str, state: tuple[str, ...]
) -> None:
    solver, _ = _surrogate(model, *state, "++surrogate.output=residual", answer=0.25)
    frame = _state(solver)

    out = solver.predict(_carrier(solver, **frame))

    for partition, name in solver.output_keys:
        torch.testing.assert_close(
            getattr(out, partition)[name], solver.numeric.tensor(frame[name] + 0.25)
        )


def test_a_direct_network_is_read_back_from_the_centre_of_its_representation() -> None:
    """The network sees ``(f - w) / (sqrt(w) u)``, so what it answers is read back as
    ``w + sqrt(w) u * answer`` and not as ``sqrt(w) u * answer``: the map from the
    window to the next state does not depend on the representation."""
    solver, _ = _surrogate(
        "block_cnn",
        *POPULATIONS,
        "++surrogate.output=direct",
        "++surrogate.representation.input.kind=physics",
        f"++surrogate.physics_scale={PHYSICS_SCALE}",
        answer=1.0,
    )
    assert solver.lattice is not None
    w = solver.lattice.static_weights.reshape(1, -1, 1, 1)

    out = solver.predict(_carrier(solver, **_state(solver)))

    torch.testing.assert_close(
        out.dists["F"],
        (w + w.sqrt() * PHYSICS_SCALE).expand_as(out.dists["F"]),
        atol=1e-6,
        rtol=1e-6,
    )


def test_the_fno_reads_a_window_and_a_residual_corrects_its_extrapolation() -> None:
    solver, probe = _surrogate(
        "fno",
        *OBSERVABLES,
        "++surrogate.output=residual",
        "++surrogate.history=2",
        "++surrogate.extrapolation_order=1",
        answer=0.0,
    )
    now, before = _state(solver), _state(solver)
    frames = now | {f"{name}_lag1": value for name, value in before.items()}

    out = solver.predict(_carrier(solver, **frames))

    n_state = sum(channels for _, _, channels in solver.state)
    assert probe.seen is not None
    assert probe.seen.shape[1] == 2 * n_state
    for name in now:
        torch.testing.assert_close(
            out.observables[name], solver.numeric.tensor(2 * now[name] - before[name])
        )
        assert torch.equal(
            out.observables[f"{name}_lag1"], solver.numeric.tensor(now[name])
        )


@pytest.mark.parametrize(
    ("fields", "predicted"),
    [
        (
            {"dists": [], "observables": ["density", "velocity"]},
            ["density", "velocity"],
        ),
        ({"dists": ["F"], "observables": ["density", "velocity"]}, []),
        (
            {
                "dists": [],
                "observables": ["density", "velocity"],
                "output_observables": ["density"],
            },
            ["density"],
        ),
    ],
    ids=["macroscopic-predicts-all", "populations-predict-none", "stated-wins"],
)
def test_the_observables_a_network_predicts_default_from_its_state(
    fields: dict[str, Any], predicted: list[str]
) -> None:
    config = FNOSurrogateModelConfig(hidden_channels=8, n_dim=2, channels=12, **fields)

    assert config.output_observables == predicted


@pytest.mark.parametrize(
    "config_of", [FNOSurrogateModelConfig, BlockCNNSurrogateModelConfig]
)
def test_a_direct_network_has_no_extrapolation_to_correct(config_of: Any) -> None:  # noqa: ANN401
    with pytest.raises(ValidationError, match="direct network has none"):
        config_of(
            hidden_channels=8,
            n_dim=2,
            channels=18,
            dists=["F"],
            history=2,
            output="direct",
            extrapolation_order=1,
        )


def test_each_architecture_keeps_its_own_default_output() -> None:
    common: dict[str, Any] = {
        "hidden_channels": 8,
        "n_dim": 2,
        "channels": 9,
        "dists": ["F"],
    }

    assert FNOSurrogateModelConfig(**common).output == "direct"
    assert BlockCNNSurrogateModelConfig(**common).output == "residual"
