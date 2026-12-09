# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Slurm policy checks and job submission for the machine scripts of Neurde.

The package checks a resource request against the limits of a machine and builds, runs
and parses the submit commands. It also holds the job chains under ``chain``.
"""

from neurde.runtime.slurm.policy import (
    SlurmPolicyError,
    SlurmRequest,
    parse_walltime_minutes,
    validate_request,
)
from neurde.runtime.slurm.submit import (
    SlurmSubmitOptions,
    build_submit_command,
    parse_sbatch_job_id,
    submit_job,
)

__all__ = [
    "SlurmPolicyError",
    "SlurmRequest",
    "SlurmSubmitOptions",
    "build_submit_command",
    "parse_sbatch_job_id",
    "parse_walltime_minutes",
    "submit_job",
    "validate_request",
]
