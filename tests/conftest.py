# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest
import torch
from hypothesis import HealthCheck, settings
from neurde.config.project import PROJECT_ENV
from neurde.context.assets import CACHE_DIR_ENV
from neurde.logging import NeurdeProcessLog

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Hypothesis profiles (tests/README.md rule 11). ``dev`` is the default; CI selects
# ``ci`` through HYPOTHESIS_PROFILE; ``thorough`` is for hunting, by hand. No profile
# has a deadline: a property is judged on what it computes, not how long a loaded
# machine (parallel workers, coverage tracing) takes to compute it; rule 10 bounds
# duration.
settings.register_profile(
    "ci",
    max_examples=100,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile("dev", max_examples=30, deadline=None)
settings.register_profile("thorough", max_examples=1000, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))


def pytest_configure(config: pytest.Config) -> None:
    """
    Fix the process environment before any worker starts or any test runs.

    Runs in the controller first, so what it sets is inherited by every xdist worker and
    by the apps a test launches as subprocesses (`tests/support/session.py` says why).
    """
    from tests.support.session import parallel_thread_pins, selects_gpu

    # the repository is the project the tests read presets, models and cases from
    os.environ[PROJECT_ENV] = str(REPO_ROOT)

    if config.getoption("numprocesses", default=None) or hasattr(config, "workerinput"):
        os.environ.update(parallel_thread_pins(dict(os.environ)))
    if not selects_gpu(config.getoption("markexpr", default="") or ""):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if not hasattr(config, "workerinput"):
        # a run's assets are fetched into the cache: tests write theirs to a directory of
        # their own, which the workers inherit, and not to the user's cache
        cache = tempfile.mkdtemp(prefix="neurde-test-cache-")
        os.environ[CACHE_DIR_ENV] = cache
        config.add_cleanup(lambda: shutil.rmtree(cache, ignore_errors=True))


def _inductor_works() -> bool:
    """
    Whether ``torch.compile`` can build and run a kernel on this machine.

    Inductor's CPU backend shells out to a C++ compiler; a broken toolchain is an
    environment fact, not a test failure.
    """
    try:
        torch._dynamo.reset()
        fn = torch.compile(lambda x: x * 2 + 1)
        out = fn(torch.ones(4, dtype=torch.float64))
        return bool(torch.equal(out, torch.full((4,), 3.0, dtype=torch.float64)))
    except Exception:
        return False
    finally:
        torch._dynamo.reset()


_INDUCTOR_AVAILABLE: bool | None = None


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip ``gpu`` tests with no CUDA device and ``compile`` tests with no working
    Inductor."""
    global _INDUCTOR_AVAILABLE
    if item.get_closest_marker("gpu") is not None and not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    if item.get_closest_marker("compile") is None:
        return
    if _INDUCTOR_AVAILABLE is None:
        _INDUCTOR_AVAILABLE = _inductor_works()
    if not _INDUCTOR_AVAILABLE:
        pytest.skip("torch.compile (Inductor) cannot build kernels on this machine")


def pytest_runtest_teardown(item: pytest.Item) -> None:
    """
    Drop Dynamo's compiled-graph state after every ``@pytest.mark.compile`` test.

    Compile parity tests must not leak guards or graphs into later tests (warm-start
    replay, other kernels sharing Dynamo's recompile bucket).
    """
    if item.get_closest_marker("compile") is not None:
        torch._dynamo.reset()


@pytest.fixture
def process_log() -> NeurdeProcessLog:
    """Quiet process logger for model / solver construction in tests."""
    return NeurdeProcessLog.null("neurde.tests")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip ``@pytest.mark.distributed`` tests off Linux: torchrun + gloo hangs on macOS
    hostnames."""
    if sys.platform == "linux":
        return
    skip = pytest.mark.skip(
        reason="torchrun + gloo hostname resolution hangs off Linux "
        "(multi-process tests run on Linux)"
    )
    for item in items:
        if item.get_closest_marker("distributed") is not None:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def default_dtype_restored():
    """
    Leave torch's default dtype as the test found it.

    The simulate driver sets it from ``precision.dtype`` for the process and does not put
    it back, so a test that runs a float64 rollout in-process would change what every
    later test on the same worker builds its layers in.
    """
    previous = torch.get_default_dtype()
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


@pytest.fixture
def float64_default():
    """Run a test with float64 as torch's default dtype, restoring the previous one."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)
