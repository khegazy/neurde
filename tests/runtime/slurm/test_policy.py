# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/runtime/slurm/policy.py`: the queue limits a request is checked against before
it is submitted (Frontier and Perlmutter): what each machine accepts and refuses."""

from __future__ import annotations

import pytest
from neurde.runtime.slurm import (
    SlurmPolicyError,
    SlurmRequest,
    parse_walltime_minutes,
    validate,
    validate_request,
)


@pytest.mark.parametrize(
    ("walltime", "minutes"),
    [
        pytest.param("02:00:00", 120, id="hh_mm_ss"),
        pytest.param("00:00:01", 1, id="seconds_round_up_to_a_minute"),
        pytest.param("1-00:00:00", 24 * 60, id="days"),
        pytest.param("30", 30, id="bare_number_is_minutes"),
        pytest.param("90", 90, id="bare_number_past_an_hour_is_minutes"),
        pytest.param("5:30", 6, id="minutes_seconds_round_up"),
        pytest.param("2:00:00", 120, id="hours_without_a_leading_zero"),
        pytest.param("1-12", 36 * 60, id="days_hours"),
        pytest.param("1-12:30", 36 * 60 + 30, id="days_hours_minutes"),
        pytest.param("0-01:30:30", 91, id="days_hours_minutes_seconds"),
    ],
)
def test_a_walltime_parses_to_minutes(walltime: str, minutes: int) -> None:
    assert parse_walltime_minutes(walltime) == minutes


@pytest.mark.parametrize(
    "walltime", ["", "UNLIMITED", "1:2:3:4", "-1", "1-", "1--2", "02:00:00 ", "1.5"]
)
def test_a_walltime_in_no_slurm_form_is_refused(walltime: str) -> None:
    with pytest.raises(ValueError, match="walltime"):
        parse_walltime_minutes(walltime)


def test_a_bare_time_is_minutes_to_the_policy_as_it_is_to_sbatch() -> None:
    """``--time 30`` is thirty minutes: the debug limit of Perlmutter, and not a day."""
    request = SlurmRequest(
        machine="perlmutter",
        partition="regular",
        qos="debug",
        nodes=1,
        walltime_minutes=parse_walltime_minutes("30"),
    )

    assert validate_request(request) is None


def test_frontier_accepts_small_debug_job() -> None:
    assert (
        validate_request(
            SlurmRequest(
                machine="frontier",
                partition="batch",
                qos="debug",
                nodes=1,
                walltime_minutes=120,
                gpus_per_node=8,
            )
        )
        is None
    )


def test_frontier_rejects_long_debug_job() -> None:
    with pytest.raises(SlurmPolicyError, match="debug QOS walltime"):
        validate_request(
            SlurmRequest(
                machine="frontier",
                partition="batch",
                qos="debug",
                nodes=1,
                walltime_minutes=121,
            )
        )


def test_frontier_rejects_debug_job_chains() -> None:
    with pytest.raises(SlurmPolicyError, match="job chains"):
        validate_request(
            SlurmRequest(
                machine="frontier",
                partition="batch",
                qos="debug",
                nodes=1,
                walltime_minutes=60,
                array_minutes=30,
            )
        )


def test_frontier_batch_node_bins_limit_walltime() -> None:
    validate_request(
        SlurmRequest(
            machine="frontier",
            partition="batch",
            nodes=92,
            walltime_minutes=6 * 60,
        )
    )
    with pytest.raises(SlurmPolicyError, match="must be <="):
        validate_request(
            SlurmRequest(
                machine="frontier",
                partition="batch",
                nodes=1,
                walltime_minutes=6 * 60,
            )
        )


def test_frontier_extended_limits_nodes_and_walltime() -> None:
    validate_request(
        SlurmRequest(
            machine="frontier",
            partition="extended",
            nodes=64,
            walltime_minutes=24 * 60,
        )
    )
    with pytest.raises(SlurmPolicyError, match="at most 64 nodes"):
        validate_request(
            SlurmRequest(
                machine="frontier",
                partition="extended",
                nodes=65,
                walltime_minutes=60,
            )
        )


def test_perlmutter_gpu_regular_and_premium_allow_48h() -> None:
    for qos in ("regular", "premium"):
        validate_request(
            SlurmRequest(
                machine="perlmutter",
                partition="regular",
                qos=qos,
                nodes=1,
                walltime_minutes=48 * 60,
                gpus_per_node=4,
            )
        )

    with pytest.raises(SlurmPolicyError, match="regular QOS walltime"):
        validate_request(
            SlurmRequest(
                machine="perlmutter",
                partition="regular",
                qos="regular",
                nodes=1,
                walltime_minutes=48 * 60 + 1,
            )
        )


def test_perlmutter_gpu_debug_limits_nodes_and_walltime() -> None:
    validate_request(
        SlurmRequest(
            machine="perlmutter",
            partition="regular",
            qos="debug",
            nodes=8,
            walltime_minutes=30,
            gpus_per_node=4,
        )
    )

    with pytest.raises(SlurmPolicyError, match="at most 8 nodes"):
        validate_request(
            SlurmRequest(
                machine="perlmutter",
                partition="regular",
                qos="debug",
                nodes=9,
                walltime_minutes=30,
            )
        )

    with pytest.raises(SlurmPolicyError, match="debug QOS walltime"):
        validate_request(
            SlurmRequest(
                machine="perlmutter",
                partition="regular",
                qos="debug",
                nodes=1,
                walltime_minutes=31,
            )
        )


def test_perlmutter_gpu_rejects_unsupported_qos() -> None:
    with pytest.raises(SlurmPolicyError, match="regular, debug, and premium"):
        validate_request(
            SlurmRequest(
                machine="perlmutter",
                partition="regular",
                qos="preempt",
                nodes=1,
                walltime_minutes=60,
            )
        )


def test_the_command_line_reads_a_bare_time_as_minutes() -> None:
    validate.main(
        ["perlmutter", "--partition", "regular", "--qos", "debug", "--nodes", "1"]
        + ["--time", "30"]
    )
    with pytest.raises(SystemExit) as refused:
        validate.main(
            ["perlmutter", "--partition", "regular", "--qos", "debug", "--nodes", "1"]
            + ["--time", "31"]
        )

    assert refused.value.code == 2


@pytest.mark.parametrize("array_hours", ["4", "04:00:00"])
def test_the_command_line_refuses_a_job_chain_on_frontier_debug(
    array_hours: str,
) -> None:
    with pytest.raises(SystemExit) as refused:
        validate.main(
            ["frontier", "--partition", "batch", "--qos", "debug", "--nodes", "1"]
            + ["--time", "60", "--array-hours", array_hours]
        )

    assert refused.value.code == 2
