# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The porous medium of a case (`neurde.context.porous_medium`): the fluid fraction of
every cell, read once, handed to each carrier as the ``porosity`` observable, and read
by the closures of such a medium."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.components.porous_medium import PorousMediumConfig
from neurde.config.run_models import NeurdeRunConfig
from neurde.context.porous_medium import build_porous_medium
from neurde.grid.porous_medium import PorousMedium
from neurde.simulation.access import kinetic_solver_of
from pydantic import ValidationError
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.contexts import (
    CPU64,
    case_context,
    grid_context,
    sharded_domain,
)
from tests.support.external_rollout import ExternalFrame, ExternalRolloutWriter
from tests.support.solvers import build_solver, rollout_from_case_initialize

NX, NY = 8, 6
BRUGGEMAN = "{type: bruggeman, exponent: 1.0}"
CASE = "testing/minimal_weakly"


def porosity_field() -> np.ndarray:
    """A field with a different value in every cell, so a transposed or shifted read is
    seen."""
    return (1.0 + np.arange(NX * NY).reshape(NX, NY)) / (NX * NY + 1.0)


def write_file(path: Path, **observables: np.ndarray) -> Path:
    discretization = DiscretizationConfig.model_validate(
        {
            "spatial": {"type": "provided", "grid": [NX, NY], "resolution": 1.0},
            "temporal": {"type": "provided", "grid": 4, "resolution": 1.0},
        }
    )
    with ExternalRolloutWriter(
        path,
        discretization=discretization,
        io=None,
        attrs={},
        unit_labels={},
        geometry=None,
    ) as writer:
        for step in (1, 2):
            writer.write_frame(
                step,
                ExternalFrame(
                    time=float(step),
                    # A later frame differs, so that the one the medium takes is the
                    # first recorded, not whichever is last.
                    observables={
                        name: (field if step == 1 else 0.5 * field)[None]
                        for name, field in observables.items()
                    },
                    obstacles={},
                ),
            )
    return path


def medium(config: PorousMediumConfig) -> PorousMedium:
    return build_porous_medium(
        config, layout=grid_context((NX, NY)).layout, numeric=CPU64
    )


@pytest.mark.parametrize(
    "block",
    [{}, {"value": 0.5, "path": "a.h5"}],
    ids=["no source", "two sources"],
)
def test_a_medium_states_its_porosity_one_way(block: dict[str, object]) -> None:
    with pytest.raises(ValidationError, match="one of the two"):
        PorousMediumConfig.model_validate(block)


@pytest.mark.parametrize("value", [0.0, -0.1, 1.5])
def test_a_uniform_porosity_is_a_fraction_of_fluid(value: float) -> None:
    with pytest.raises(ValidationError):
        PorousMediumConfig(value=value)


def test_a_uniform_medium_has_the_value_in_every_cell() -> None:
    porosity = medium(PorousMediumConfig(value=0.6)).porosity

    assert porosity.shape == (1, 1, NX, NY)
    torch.testing.assert_close(porosity, torch.full_like(porosity, 0.6))


def test_a_medium_read_from_a_file_is_the_files_field(tmp_path: Path) -> None:
    path = write_file(tmp_path / "coarse.h5", porosity=porosity_field())

    porosity = medium(PorousMediumConfig(path=path)).porosity

    torch.testing.assert_close(
        porosity[0, 0], torch.from_numpy(porosity_field()), rtol=0.0, atol=0.0
    )


def test_a_rank_takes_its_brick_of_the_files_field(tmp_path: Path) -> None:
    path = write_file(tmp_path / "coarse.h5", porosity=porosity_field())
    domain = sharded_domain((NX, NY), mesh_shape=(2, 1), rank=1)
    context = grid_context((NX, NY), domain=domain)

    porosity = build_porous_medium(
        PorousMediumConfig(path=path),
        layout=context.layout,
        numeric=CPU64,
    ).porosity

    assert porosity.shape == (1, 1, NX // 2, NY)
    torch.testing.assert_close(
        porosity[0, 0],
        torch.from_numpy(porosity_field()[NX // 2 :]),
        rtol=0.0,
        atol=0.0,
    )


def test_the_observable_of_the_file_is_the_one_named(tmp_path: Path) -> None:
    path = write_file(
        tmp_path / "coarse.h5",
        porosity=np.full((NX, NY), 0.9),
        fluid_fraction=porosity_field(),
    )

    porosity = medium(PorousMediumConfig(path=path, observable="fluid_fraction"))

    torch.testing.assert_close(
        porosity.porosity[0, 0], torch.from_numpy(porosity_field()), rtol=0.0, atol=0.0
    )


def test_a_file_that_records_no_porosity_is_refused(tmp_path: Path) -> None:
    path = write_file(tmp_path / "other.h5", pressure=porosity_field())

    with pytest.raises(KeyError, match="records no observable 'porosity'"):
        medium(PorousMediumConfig(path=path))


def test_a_file_of_another_grid_is_refused(tmp_path: Path) -> None:
    path = write_file(tmp_path / "coarse.h5", porosity=porosity_field())
    config = PorousMediumConfig(path=path)
    context = grid_context((NX + 2, NY))

    with pytest.raises(ValueError, match="coarse-grain the file to the grid"):
        build_porous_medium(config, layout=context.layout, numeric=CPU64)


@pytest.mark.parametrize("bad", [-0.1, 1.2, np.nan], ids=["negative", "above 1", "nan"])
def test_a_porosity_outside_zero_and_one_is_refused(tmp_path: Path, bad: float) -> None:
    field = porosity_field()
    field[3, 2] = bad
    path = write_file(tmp_path / "coarse.h5", porosity=field)

    with pytest.raises(ValueError, match="fluid fraction"):
        medium(PorousMediumConfig(path=path))


def test_the_medium_is_published_for_every_member_of_a_batch() -> None:
    state = medium(PorousMediumConfig(value=0.6)).publish(
        {"density": torch.ones(3, 1, NX, NY, dtype=torch.float64)}
    )

    porosity = state["porosity"]
    assert isinstance(porosity, torch.Tensor)
    assert porosity.shape == (3, 1, NX, NY)


def test_a_state_that_brings_its_own_porosity_keeps_it() -> None:
    own = torch.full((1, 1, NX, NY), 0.3, dtype=torch.float64)

    state = medium(PorousMediumConfig(value=0.6)).publish({"porosity": own})

    assert state["porosity"] is own


def overrides(*closure: str) -> list[str]:
    block = [f"+case.subgrid.effective={body}" for body in closure]
    return [
        "++case.physics.parameters.reference.density=2.0",
        "collision@case.collision=bgk",
        "++case.discretization.spatial.grid=[16,16]",
        "++case.discretization.temporal.grid=20",
        "++case.collision.stabilizer=null",
        *block,
    ]


def first_viscous_time(
    run_cfg: NeurdeRunConfig,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The viscous time the collision of the run's first step relaxed with, and the
    observables the run recorded."""
    solver, discretization = build_solver(run_cfg)
    seen: list[torch.Tensor] = []
    collision = kinetic_solver_of(solver).collision
    assert isinstance(collision, torch.nn.Module)
    collision.register_forward_hook(
        lambda _module, args, _kwargs, _output: seen.append(
            args[0].mesoscopic["viscous_time_F"].clone()
        ),
        with_kwargs=True,
    )
    _, observables = rollout_from_case_initialize(
        solver, run_cfg, discretization, steps=2
    )
    return seen[0], observables


def test_a_closure_that_reads_the_porosity_needs_a_medium_to_read_it_from() -> None:
    run_cfg = compose_case(CASE, overrides(BRUGGEMAN))

    with pytest.raises(ValueError, match="porosity"):
        build_solver(run_cfg)


def test_the_porosity_of_the_case_scales_the_viscosity_of_its_closure() -> None:
    plain = compose_case(CASE, overrides())
    closed = compose_case(
        CASE, [*overrides(BRUGGEMAN), "++case.porous_medium={value: 0.5}"]
    )

    physical, _ = first_viscous_time(plain)
    scaled, observables = first_viscous_time(closed)

    # exponent 1: nu / 0.5, so the viscous time (tau - 1/2) doubles.
    torch.testing.assert_close(scaled, 2.0 * physical.expand_as(scaled))
    assert "porosity" not in first_viscous_time(plain)[1]
    torch.testing.assert_close(
        observables["porosity"], torch.full_like(observables["porosity"], 0.5)
    )


def test_the_grid_holds_the_medium_in_both_units() -> None:
    """The medium is a fact of the grid: the bracket's grid is the same medium."""
    run_cfg = compose_case(
        CASE, [*UNIT_VARIANTS["SI_scaled"], "++case.porous_medium={value: 0.5}"]
    )
    context = case_context(run_cfg)
    medium = context.grid.porous_medium
    assert medium is not None

    assert context.to_solver_units()
    assert context.grid.porous_medium is medium
    assert context.grid.case.porous_medium is medium
    context.to_case_units()
    assert context.grid.porous_medium is medium


def test_a_clear_fluid_has_no_medium_on_its_grid() -> None:
    assert case_context(compose_case(CASE)).grid.porous_medium is None
