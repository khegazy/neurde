# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The finite-volume member of the ``solver`` block (`neurde/config/components/solver.py`): the
transport it carries, with the defaults each of its knobs falls back to."""

from __future__ import annotations

import pytest
from neurde.config.components.solver import FiniteVolumeSolverConfig
from neurde.config.finite_volume_policy_models import (
    DugksTransportConfig,
    SemiLagrangianTransportConfig,
)
from pydantic import ValidationError
from tests.support.cases import compose_case, solver_config_of


def test_a_block_that_states_no_transport_is_the_dugks_one_with_its_defaults() -> None:
    transport = FiniteVolumeSolverConfig.model_validate({"cfl": 0.2}).transport

    assert isinstance(transport, DugksTransportConfig)
    assert transport.reconstruction.muscl is True
    assert transport.reconstruction.limiter == "van_leer"
    assert transport.face_pc.temperature_average == "sqrt"
    assert transport.seed == "muscl"


@pytest.mark.parametrize(
    ("face_pc", "expected"),
    [(None, "sqrt"), ({"temperature_average": "linear"}, "linear")],
    ids=("omitted-is-sqrt", "linear"),
)
def test_the_face_predictor_temperature_average_reaches_the_config(
    face_pc: dict[str, str] | None, expected: str
) -> None:
    transport: dict[str, object] = {"type": "dugks"}
    if face_pc is not None:
        transport["face_pc"] = face_pc

    config = FiniteVolumeSolverConfig.model_validate(
        {"cfl": 0.2, "transport": transport}
    )

    assert isinstance(config.transport, DugksTransportConfig)
    assert config.transport.face_pc.temperature_average == expected


@pytest.mark.parametrize(
    ("limited", "stated", "seed"),
    [(True, None, "muscl"), (False, None, "average"), (True, "roe", "roe")],
    ids=("muscl", "unlimited-average", "stated"),
)
def test_the_face_predictor_seed_follows_the_reconstruction_unless_stated(
    limited: bool, stated: str | None, seed: str
) -> None:
    face_pc: dict[str, object] = {} if stated is None else {"seed": stated}
    config = FiniteVolumeSolverConfig.model_validate(
        {
            "cfl": 0.2,
            "transport": {
                "type": "dugks",
                "reconstruction": {"muscl": limited},
                "face_pc": face_pc,
            },
        }
    )

    assert isinstance(config.transport, DugksTransportConfig)
    assert config.transport.seed == seed


def test_the_populations_are_reconstructed_by_mp5_unless_a_scheme_is_stated() -> None:
    default = FiniteVolumeSolverConfig.model_validate({"cfl": 0.2}).transport
    stated = FiniteVolumeSolverConfig.model_validate(
        {
            "cfl": 0.2,
            "transport": {"type": "dugks", "reconstruction": {"scheme": "van_leer"}},
        }
    ).transport
    limited = FiniteVolumeSolverConfig.model_validate(
        {
            "cfl": 0.2,
            "transport": {"type": "dugks", "reconstruction": {"limiter": "minmod"}},
        }
    ).transport

    assert isinstance(default, DugksTransportConfig)
    assert isinstance(stated, DugksTransportConfig)
    assert isinstance(limited, DugksTransportConfig)
    assert default.reconstruction.scheme == "mp5"
    assert stated.reconstruction.scheme == "van_leer"
    # the slope limiter is the seed's and the sources', not the populations'
    assert limited.reconstruction.scheme == "mp5"
    assert limited.reconstruction.limiter == "minmod"


def test_the_semi_lagrangian_reconstruction_is_mp5_unless_stated() -> None:
    default = FiniteVolumeSolverConfig.model_validate(
        {"cfl": 0.5, "transport": {"type": "semi_lagrangian"}}
    ).transport
    stated = FiniteVolumeSolverConfig.model_validate(
        {
            "cfl": 0.5,
            "transport": {"type": "semi_lagrangian", "reconstruction": "teno5"},
        }
    ).transport

    assert isinstance(default, SemiLagrangianTransportConfig)
    assert isinstance(stated, SemiLagrangianTransportConfig)
    assert default.reconstruction == "mp5"
    assert stated.reconstruction == "teno5"


def test_the_k3_limiter_is_refused_for_another_reconstruction() -> None:
    with pytest.raises(ValidationError, match="parabolic3"):
        FiniteVolumeSolverConfig.model_validate(
            {
                "cfl": 0.5,
                "transport": {
                    "type": "semi_lagrangian",
                    "reconstruction": "teno5",
                    "limiter": "k3_tvd",
                },
            }
        )


@pytest.mark.parametrize(
    "overrides",
    [
        ("++case.solver.transport.reconstruction.scheme=weno9",),
        (
            "~case.solver.transport",
            "++case.solver.transport={type: semi_lagrangian, reconstruction: weno9}",
            "++case.solver.cfl=0.5",
        ),
    ],
    ids=("dugks", "semi-lagrangian"),
)
def test_an_unknown_reconstruction_is_refused_when_the_solver_is_built(
    overrides: tuple[str, ...],
) -> None:
    from tests.support.cases import compose_case
    from tests.support.solvers import build_finite_volume

    with pytest.raises(ValueError, match="reconstruction"):
        build_finite_volume(
            compose_case("testing/finite_volume_2d_uniform", list(overrides))
        )


def test_the_semi_lagrangian_transport_has_the_limiter_of_the_k3_profile() -> None:
    config = FiniteVolumeSolverConfig.model_validate(
        {"cfl": 0.5, "transport": {"type": "semi_lagrangian"}}
    )

    transport = config.transport
    assert isinstance(transport, SemiLagrangianTransportConfig)
    assert transport.limiter == "none"
    limited = FiniteVolumeSolverConfig.model_validate(
        {
            "cfl": 0.5,
            "transport": {
                "type": "semi_lagrangian",
                "reconstruction": "parabolic3",
                "limiter": "k3_tvd",
            },
        }
    )
    assert isinstance(limited.transport, SemiLagrangianTransportConfig)
    assert limited.transport.limiter == "k3_tvd"


@pytest.mark.parametrize(
    "transport",
    [
        {"type": "semi_lagrangian", "face_pc": {"seed": "muscl"}},
        {"type": "dugks", "limiter": "k3_tvd"},
        {"type": "upwind"},
        {"type": "semi_lagrangian", "limiter": "k3_tvd_symmetric"},
        {"type": "semi_lagrangian", "kernel": "k3"},
        {"type": "semi_lagrangian", "conservation": "flux"},
        {"type": "semi_lagrangian", "rounds": 3},
    ],
    ids=(
        "dugks-knob-on-sl",
        "sl-knob-on-dugks",
        "unknown-type",
        "unknown-limiter",
        "removed-kernel",
        "removed-conservation",
        "removed-rounds",
    ),
)
def test_a_knob_of_the_other_transport_or_an_unknown_name_is_refused(
    transport: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        FiniteVolumeSolverConfig.model_validate({"cfl": 0.2, "transport": transport})


def test_the_k3_limiter_of_the_flux_read_is_for_a_sweep_of_at_most_a_cell() -> None:
    k3 = {
        "type": "semi_lagrangian",
        "reconstruction": "parabolic3",
        "limiter": "k3_tvd",
    }
    with pytest.raises(ValidationError, match="at most one cell"):
        FiniteVolumeSolverConfig.model_validate({"cfl": 1.5, "transport": k3})
    assert FiniteVolumeSolverConfig.model_validate({"cfl": 1.0, "transport": k3})
    assert FiniteVolumeSolverConfig.model_validate(
        {"cfl": 2.5, "transport": {"type": "semi_lagrangian"}}
    )


def test_the_semi_lagrangian_presets_are_the_unlimited_and_the_limited_read() -> None:
    for preset, limiter in (
        ("semi_lagrangian", "none"),
        ("semi_lagrangian_tvd", "k3_tvd"),
    ):
        run_cfg = compose_case(
            "sod/default", [f"solver@case.solver=finite_volume_{preset}"]
        )

        solver = solver_config_of(run_cfg, FiniteVolumeSolverConfig)
        transport = solver.transport
        assert isinstance(transport, SemiLagrangianTransportConfig)
        assert transport.limiter == limiter
        assert solver.cfl == 0.5


@pytest.mark.parametrize(
    "transport",
    [
        {"type": "dugks", "face_pc": {"early_exit": False}},
        {"type": "dugks", "face_pc": {"compaction_min_faces": 128}},
        {"type": "semi_lagrangian", "early_exit": False},
        {"type": "semi_lagrangian", "compaction_min_positions": 1},
    ],
    ids=("dugks-early-exit", "dugks-compaction", "sl-early-exit", "sl-compaction"),
)
def test_the_per_position_early_exit_and_compaction_knobs_are_gone(
    transport: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        FiniteVolumeSolverConfig.model_validate({"cfl": 0.2, "transport": transport})


def test_a_block_that_states_no_vacuum_density_has_none() -> None:
    assert FiniteVolumeSolverConfig.model_validate({"cfl": 0.2}).vacuum_density is None


@pytest.mark.parametrize("density", (0.0, -1.0e-4, 1.0, 2.0))
def test_a_vacuum_density_is_a_fraction_of_the_reference_density(
    density: float,
) -> None:
    with pytest.raises(ValidationError):
        FiniteVolumeSolverConfig.model_validate({"cfl": 0.2, "vacuum_density": density})


def test_a_vacuum_density_reaches_the_config() -> None:
    config = FiniteVolumeSolverConfig.model_validate(
        {"cfl": 0.2, "vacuum_density": 1.0e-4}
    )

    assert config.vacuum_density == 1.0e-4
