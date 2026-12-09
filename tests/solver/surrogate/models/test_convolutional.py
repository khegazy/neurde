# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The U-Net and CNO surrogates: `neurde/solver/surrogate/models/{unet,cno}.py`.

Both halve the grid, so the tests read what that asks of them: any grid size runs, a
periodic network commutes with a shift of the grid by its coarsest stride, a solver trains
on a thinned rollout, and a config that cannot be built is refused at compose.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from neurde.config.components.solver import SurrogateSolverConfig
from neurde.config.components.surrogate import (
    CNOSurrogateModelConfig,
    UNetSurrogateModelConfig,
)
from neurde.solver.surrogate.convolutional import ConvolutionalSurrogate
from neurde.solver.surrogate.models.cno import CNOSolver, resample
from neurde.solver.surrogate.models.unet import UNetSolver
from pydantic import ValidationError
from tests.support.assertions import narrow
from tests.support.cases import compose_case, solver_config_of
from tests.support.solvers import surrogate_for
from tests.support.training import accumulate_gradients, trainer_for

CASE = "testing/minimal_compressible"
OBSERVABLES = ("++surrogate.dists=[]", "++surrogate.observables=[density,velocity]")
SMALL = {
    "unet": (
        "++surrogate.hidden_channels=8",
        "++surrogate.n_levels=2",
        "++surrogate.n_res_blocks=1",
    ),
    "cno": (
        "++surrogate.channel_multiplier=4",
        "++surrogate.n_levels=2",
        "++surrogate.n_res=1",
        "++surrogate.n_res_neck=1",
    ),
}
SOLVERS = {"unet": UNetSolver, "cno": CNOSolver}
STRIDE = 4  # 2 ** n_levels of SMALL


def built(model: str, *overrides: str) -> ConvolutionalSurrogate:
    """The solver of *model*, its network in double precision for exact comparisons."""
    solver = surrogate_for(
        CASE,
        *OBSERVABLES,
        *SMALL[model],
        *overrides,
        "precision.dtype=float64",
        model=model,
    )
    solver = narrow(solver, ConvolutionalSurrogate)
    solver.network.double()
    return solver


@pytest.mark.parametrize("model", ["unet", "cno"])
def test_compose_builds_the_hosted_solver_of_the_model(model: str) -> None:
    solver = built(model)

    assert isinstance(solver, SOLVERS[model])
    assert solver.size_multiple == STRIDE
    assert sum(p.numel() for p in solver.network.parameters()) > 0


@pytest.mark.parametrize("model", ["unet", "cno"])
@pytest.mark.parametrize("grid", [(32, 32), (30, 34), (8, 12)])
def test_any_grid_size_runs_and_keeps_its_shape(
    model: str, grid: tuple[int, int]
) -> None:
    solver = built(model)
    features = torch.randn(2, solver.channels, *grid, dtype=torch.float64)

    padded = solver.pad_input(features)
    output = solver.crop_output(solver.network.eval()(padded), *grid)

    assert all(side % STRIDE == 0 for side in padded.shape[-2:])
    assert output.shape[-2:] == grid
    assert output.shape[1] == sum(solver.output_channels)


@pytest.mark.parametrize("model", ["unet", "cno"])
def test_a_periodic_network_commutes_with_a_shift_by_the_coarsest_stride(
    model: str,
) -> None:
    solver = (
        built(model, "++surrogate.use_bn=false") if model == "cno" else built(model)
    )
    network = solver.network.eval()
    x = torch.randn(1, solver.channels, 32, 32, dtype=torch.float64)
    shift = (STRIDE, 2 * STRIDE)

    shifted_output = torch.roll(network(x), shift, dims=(-2, -1))
    output_of_shifted = network(torch.roll(x, shift, dims=(-2, -1)))

    assert torch.allclose(shifted_output, output_of_shifted, atol=1e-10)


@pytest.mark.parametrize("model", ["unet", "cno"])
def test_a_network_with_walls_does_not_wrap_around_the_domain(model: str) -> None:
    solver = built(model, "++surrogate.use_periodic_bc=false")
    network = solver.network.eval()
    x = torch.randn(1, solver.channels, 32, 32, dtype=torch.float64)
    shift = (STRIDE, 2 * STRIDE)

    shifted_output = torch.roll(network(x), shift, dims=(-2, -1))
    output_of_shifted = network(torch.roll(x, shift, dims=(-2, -1)))

    assert not torch.allclose(shifted_output, output_of_shifted, atol=1e-6)


@pytest.mark.parametrize(
    ("scale", "cells_in", "cells_out"),
    [(0.5, 2, 1), (0.25, 4, 1), (2.0, 1, 2)],
    ids=["down-2", "down-4", "up-2"],
)
def test_a_periodic_resampling_commutes_with_a_shift_of_its_cells(
    scale: float, cells_in: int, cells_out: int
) -> None:
    """A shift of ``cells_in`` cells of the map is a shift of ``cells_out`` cells of the
    result, which the filter keeps whole only when no edge enters it."""
    size = int(16 * scale)
    x = torch.randn(1, 2, 16, 16, dtype=torch.float64)

    shifted = torch.roll(
        resample(x, (size, size), periodic=True), (cells_out,) * 2, dims=(-2, -1)
    )
    resampled = resample(
        torch.roll(x, (cells_in,) * 2, dims=(-2, -1)), (size, size), periodic=True
    )

    assert torch.allclose(shifted, resampled, atol=1e-12)


@pytest.mark.parametrize("model", ["unet", "cno"])
def test_a_thinned_rollout_trains_the_network(tmp_path: Path, model: str) -> None:
    trainer, net = trainer_for(
        CASE,
        f"surrogate={model}",
        *SMALL[model],
        task="train_surrogate",
        tmp_path=tmp_path,
        rollout_io={"save_every_n": 3},
        batch_size=2,
        grid=(16, 16),
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)

    net.zero_grad()
    loss = accumulate_gradients(trainer, net, sample)

    assert loss == loss
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())


@pytest.mark.parametrize(
    ("model", "block", "make"),
    [
        (
            "unet",
            UNetSurrogateModelConfig,
            lambda: UNetSurrogateModelConfig(
                n_dim=3, channels=1, observables=["density"], hidden_channels=8
            ),
        ),
        (
            "cno",
            CNOSurrogateModelConfig,
            lambda: CNOSurrogateModelConfig(
                n_dim=3, channels=1, observables=["density"], channel_multiplier=4
            ),
        ),
    ],
)
def test_a_convolutional_model_is_two_dimensional_and_predicts_a_correction(
    model: str,
    block: type[UNetSurrogateModelConfig | CNOSurrogateModelConfig],
    make: Callable[[], object],
) -> None:
    run_cfg = compose_case(
        "testing/minimal",
        ["task=train_surrogate", "solver=surrogate", f"surrogate={model}"],
    )
    config = solver_config_of(run_cfg, SurrogateSolverConfig).model

    assert isinstance(config, block)
    assert config.output == "residual"
    with pytest.raises(ValidationError, match=f"{model} convolves 2 spatial axes"):
        make()
