# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The verification of a case against a paper or an analytic result.

The runs are separate from pytest, because long rollouts and literature gates live here. The
package loads the verifier of a case from ``simulations/<group>/verify.py``, as an initial
condition comes from ``initialize.py``. It offers the entry point ``run_verification``, the
loader of the hooks, and the ``VerificationReport`` they return.
"""

from __future__ import annotations

from neurde.verification.load import (
    VerifyArtifacts,
    VerifyCaseFn,
    VerifyCfg,
    VerifyFn,
    VerifyHookReturn,
    load_verify,
    run_case_verify,
)
from neurde.verification.report import VerificationReport
from neurde.verification.run import run_verification

__all__ = [
    "VerificationReport",
    "VerifyArtifacts",
    "VerifyCaseFn",
    "VerifyCfg",
    "VerifyFn",
    "VerifyHookReturn",
    "load_verify",
    "run_case_verify",
    "run_verification",
]
