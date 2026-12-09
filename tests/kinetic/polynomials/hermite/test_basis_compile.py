# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/kinetic/polynomials/hermite/basis.py`: per-kernel eager vs ``torch.compile``
parity for the finite-volume solver Grad / Hermite hot path.

Live moments and Grad expansions use ``(B, Q, *spatial)``. The trailing-Q eager
reference lives in :mod:`neurde.kinetic.polynomials.hermite.kernels.reconstruct_engine`; the
compile dispatch sits on the public entry points, so every test calls the public
function with dispatch off (eager), warms the compiled graph, and compares the compiled
and cache-hit results with eager. Float32 rows use looser tolerances than
float64 ones because compile may reorder reductions.

The CUDA rows carry the ``gpu`` marker; CPU rows run wherever Inductor can build.
The inputs are seeded draws, not Hypothesis examples: a compile per example would
cost minutes for no additional coverage of the dispatch.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TypedDict

import pytest
import torch
from neurde.context.numeric import Numeric
from neurde.kinetic.contracts import GradPopulationContract, NodeFrame
from neurde.kinetic.polynomials.hermite.basis import (
    compiled_exponent_kernel,
    grad_cascade_cache,
    hermite_basis,
    hermite_coeffs_from_raw_moments,
    hermite_reconstruct_cache,
    moment_exponents,
    moments,
    moments_cache,
    moments_from_frame,
    tensor_product_hermite_reconstruct,
)
from neurde.kinetic.polynomials.hermite.kernels.reconstruct_engine import (
    moments_field_axes,
)
from neurde.lattice import Lattice, velocity_set
from neurde.utils.compile import compile_scope

pytestmark = [pytest.mark.compile, pytest.mark.usefixtures("clear_kernel_caches")]

ExponentTable = tuple[tuple[int, ...], ...]

CPU_ROWS = [("cpu", torch.float64), ("cpu", torch.float32)]
GPU_ROWS = [
    pytest.param("cuda", torch.float64, marks=pytest.mark.gpu),
    pytest.param("cuda", torch.float32, marks=pytest.mark.gpu),
]
DEVICE_DTYPE = pytest.mark.parametrize(
    ("device", "dtype"),
    [*CPU_ROWS, *GPU_ROWS],
    ids=("cpu-float64", "cpu-float32", "cuda-float64", "cuda-float32"),
)
"""Every device / precision pair a kernel runs in."""

F_TABLE: ExponentTable = moment_exponents(2, 3)
G_TABLE: ExponentTable = moment_exponents(2, 2)
ORDER3_1D: ExponentTable = moment_exponents(1, 3)
ORDER2_1D: ExponentTable = moment_exponents(1, 2)


@pytest.fixture
def clear_kernel_caches() -> Iterator[None]:
    caches = (moments_cache, grad_cascade_cache, hermite_reconstruct_cache)
    for cache in caches:
        cache.clear()
    yield
    for cache in caches:
        cache.clear()


class Tolerance(TypedDict):
    """What `torch.testing.assert_close` takes to compare to a tolerance."""

    rtol: float
    atol: float


def _tol(
    dtype: torch.dtype,
    *,
    f32: tuple[float, float] = (1e-5, 1e-5),
    f64: tuple[float, float] = (0.0, 2e-12),
) -> Tolerance:
    """``assert_close`` tolerances ``(rtol, atol)`` for *dtype*."""
    rtol, atol = f32 if dtype is torch.float32 else f64
    return {"rtol": rtol, "atol": atol}


def _warm(fn: Callable[..., object], *args: object, **kwargs: object) -> None:
    """Capture the compiled graph before the parity comparison."""
    with compile_scope(True):
        fn(*args, **kwargs)


def _frames_2d(
    device: str, dtype: torch.dtype, nx: int, seed: int
) -> tuple[torch.Tensor, ...]:
    """D2Q16 populations and a source / destination frame pair over ``nx`` cells."""
    torch.manual_seed(seed)
    populations = torch.randn(1, 16, nx, device=device, dtype=dtype)
    u_src = 0.1 * torch.randn(1, 2, nx, device=device, dtype=dtype)
    T_src = 1.0 + 0.1 * torch.rand(1, 1, nx, device=device, dtype=dtype)
    u_dst = 0.05 * torch.randn(1, 2, nx, device=device, dtype=dtype)
    T_dst = 0.9 + 0.15 * torch.rand(1, 1, nx, device=device, dtype=dtype)
    return populations, u_src, T_src, u_dst, T_dst


# --------------------------------------------------------------------------- #
# Moments (live layout)
# --------------------------------------------------------------------------- #


@DEVICE_DTYPE
@pytest.mark.parametrize(
    ("nx", "velocity_dim", "exponents"),
    [
        (64, 1, ORDER3_1D),
        (600, 1, ORDER3_1D),
        (64, 1, ORDER2_1D),
        (16, 2, F_TABLE),
        (64, 2, G_TABLE),
    ],
    ids=("1d_o3_n64", "1d_o3_n600", "1d_o2_n64", "2d_f_n16", "2d_g_n64"),
)
def test_moments_compile_matches_eager(
    device: str,
    dtype: torch.dtype,
    nx: int,
    velocity_dim: int,
    exponents: ExponentTable,
) -> None:
    """Every standard exponent table (1-D order 3 / 2, 2-D f / g) has its own graph."""
    torch.manual_seed(10)
    populations = torch.randn(1, 16, nx, device=device, dtype=dtype)
    v = torch.randn(1, 16, velocity_dim, nx, device=device, dtype=dtype)
    reference = moments_field_axes(populations, v, exponents)

    with compile_scope(False):
        off = moments(populations, v, exponents)
    torch.testing.assert_close(off, reference, rtol=0.0, atol=0.0)

    _warm(moments, populations, v, exponents)
    with compile_scope(True):
        compiled = moments(populations, v, exponents)
        cached = moments(populations, v, exponents)
    torch.testing.assert_close(compiled, reference, **_tol(dtype))
    torch.testing.assert_close(cached, compiled, **_tol(dtype))


@DEVICE_DTYPE
@pytest.mark.parametrize("exponents", [F_TABLE, G_TABLE], ids=("f", "g"))
def test_moments_from_frame_compile_matches_eager(
    device: str, dtype: torch.dtype, exponents: ExponentTable
) -> None:
    torch.manual_seed(11)
    lat = Lattice(
        velocity_set("D2Q16"), Numeric(dtype=dtype, device=torch.device(device))
    )
    populations = torch.randn(1, 16, 64, device=device, dtype=dtype)
    u = 0.1 * torch.randn(1, 2, 64, device=device, dtype=dtype)
    T = 1.0 + 0.1 * torch.rand(1, 1, 64, device=device, dtype=dtype)
    frame = NodeFrame(velocity=u, temperature=T)

    with compile_scope(False):
        eager = moments_from_frame(populations, lat, frame, exponents)
    _warm(moments_from_frame, populations, lat, frame, exponents)
    with compile_scope(True):
        compiled = moments_from_frame(populations, lat, frame, exponents)
    for exponent in exponents:
        torch.testing.assert_close(compiled[exponent], eager[exponent], **_tol(dtype))


# --------------------------------------------------------------------------- #
# Grad cascade, Hermite reconstruction
# --------------------------------------------------------------------------- #


def _hermite_inputs(
    device: str, dtype: torch.dtype, nx: int, grad_contract: GradPopulationContract
) -> tuple[
    dict[tuple[int, ...], torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
    ExponentTable,
]:
    """Source moments and destination frame for an f (order 3) or g (order 2)
    cascade."""
    lat = Lattice(
        velocity_set("D2Q16"), Numeric(dtype=dtype, device=torch.device(device))
    )
    populations, u_src, T_src, u_dst, T_dst = _frames_2d(device, dtype, nx, seed=12)
    max_order = 3 if grad_contract == GradPopulationContract.F else 2
    exponents = moment_exponents(2, max_order)
    measured = moments_from_frame(
        populations, lat, NodeFrame(velocity=u_src, temperature=T_src), exponents
    )
    TL = torch.tensor(1.0, device=device, dtype=dtype)
    return measured, u_dst.movedim(1, -1), T_dst[:, 0], TL, max_order, exponents


def _double(x: torch.Tensor) -> torch.Tensor:
    return 2 * x


def test_an_exponent_kernel_first_reached_while_tracing_is_not_cached() -> None:
    """Dynamo inlines a nested compile and hands back the plain function; cached, that
    function would be what every later eager call runs, uncompiled."""
    cache: dict[ExponentTable, Callable[..., torch.Tensor]] = {}
    exponents = moment_exponents(2, 2)

    @torch.compile
    def traced(x: torch.Tensor) -> torch.Tensor:
        return compiled_exponent_kernel(cache, exponents, lambda _: _double)(x)

    x = torch.ones(3, dtype=torch.float64)
    assert torch.equal(traced(x), 2 * x)
    assert not cache

    kernel = compiled_exponent_kernel(cache, exponents, lambda _: _double)
    assert torch.equal(kernel(x), 2 * x)
    assert len(cache) == 1
    assert next(iter(cache.values())) is not _double


def test_the_grad_cascade_first_reached_while_tracing_is_not_cached() -> None:
    measured, u_dst, T_dst, TL, max_order, exponents = _hermite_inputs(
        "cpu", torch.float64, 16, GradPopulationContract.F
    )

    def solve() -> torch.Tensor:
        return hermite_coeffs_from_raw_moments(
            measured,
            u_dst,
            T_dst,
            TL,
            exponents,
            max_order=max_order,
            floor=float(torch.finfo(torch.float64).tiny),
        )[exponents[0]]

    @torch.compile
    def traced(offset: torch.Tensor) -> torch.Tensor:
        return solve() + offset

    with compile_scope(True):
        traced(torch.zeros((), dtype=torch.float64))
        assert not grad_cascade_cache
        solve()
        assert len(grad_cascade_cache) == 1


@DEVICE_DTYPE
@pytest.mark.parametrize(
    "grad_contract", [GradPopulationContract.F, GradPopulationContract.G]
)
@pytest.mark.parametrize("nx", [16, 600], ids=("n16", "n600"))
def test_hermite_coeffs_compile_matches_eager(
    device: str, dtype: torch.dtype, grad_contract: GradPopulationContract, nx: int
) -> None:
    """The Grad cascade behind the public coefficient solve, per contract and size."""
    measured, u_dst, T_dst, TL, max_order, exponents = _hermite_inputs(
        device, dtype, nx, grad_contract
    )
    floor = float(torch.finfo(dtype).tiny)

    def call() -> dict[tuple[int, ...], torch.Tensor]:
        return hermite_coeffs_from_raw_moments(
            measured,
            u_dst,
            T_dst,
            TL,
            exponents,
            max_order=max_order,
            floor=floor,
        )

    with compile_scope(False):
        eager = call()
    _warm(call)
    with compile_scope(True):
        compiled = call()
        cached = call()
    for exponent in exponents:
        torch.testing.assert_close(compiled[exponent], eager[exponent], **_tol(dtype))
        torch.testing.assert_close(cached[exponent], compiled[exponent], **_tol(dtype))


@DEVICE_DTYPE
@pytest.mark.parametrize(
    "grad_contract", [GradPopulationContract.F, GradPopulationContract.G]
)
@pytest.mark.parametrize("nx", [16, 600], ids=("n16", "n600"))
def test_tensor_product_hermite_reconstruct_compile_matches_eager(
    device: str, dtype: torch.dtype, grad_contract: GradPopulationContract, nx: int
) -> None:
    """The public live-layout reconstruct dispatches through compile when enabled."""
    measured, u_dst, T_dst, TL, max_order, exponents = _hermite_inputs(
        device, dtype, nx, grad_contract
    )
    lat = Lattice(
        velocity_set("D2Q16"), Numeric(dtype=dtype, device=torch.device(device))
    )
    coeffs = hermite_coeffs_from_raw_moments(
        measured,
        u_dst,
        T_dst,
        TL,
        exponents,
        max_order=max_order,
        floor=lat.numeric.floor,
    )
    bases = hermite_basis(lat.velocities.to(dtype=dtype), TL, max_order)
    out = torch.zeros(1, 16, nx, device=device, dtype=dtype)

    def call() -> torch.Tensor:
        return tensor_product_hermite_reconstruct(coeffs, bases, out.clone())

    with compile_scope(False):
        eager = call()
    _warm(call)
    with compile_scope(True):
        compiled = call()
        cached = call()
    assert eager.shape == out.shape
    torch.testing.assert_close(compiled, eager, **_tol(dtype))
    torch.testing.assert_close(cached, compiled, **_tol(dtype))


# --------------------------------------------------------------------------- #
# Production kernels on one D2Q16 state
# --------------------------------------------------------------------------- #


def _production_ops(device: str) -> dict[str, Callable[[], torch.Tensor]]:
    """The production kernels as thunks over one float64 D2Q16 state."""
    dtype = torch.float64
    lat = Lattice(
        velocity_set("D2Q16"), Numeric(dtype=dtype, device=torch.device(device))
    )
    c = lat.velocities.to(dtype=dtype)
    TL = torch.tensor(1.0, device=device, dtype=dtype)
    nx = 64
    pops, u_src, T_src, u_dst, T_dst = _frames_2d(device, dtype, nx, seed=31)
    exponents = moment_exponents(2, 3)
    v = lat.peculiar_velocities(u_src, T_src)
    frame_moments = moments_from_frame(
        pops, lat, NodeFrame(velocity=u_src, temperature=T_src), exponents
    )
    coeffs = hermite_coeffs_from_raw_moments(
        frame_moments,
        u_dst.movedim(1, -1),
        T_dst[:, 0],
        TL,
        exponents,
        max_order=3,
        floor=lat.numeric.floor,
    )
    bases = hermite_basis(c, TL, 3)
    return {
        "moments": lambda: moments(pops, v, exponents),
        "hermite_reconstruct": lambda: tensor_product_hermite_reconstruct(
            coeffs, bases, torch.zeros_like(pops)
        ),
    }


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("kernel", ["moments", "hermite_reconstruct"])
def test_production_kernel_compile_matches_eager(device: str, kernel: str) -> None:
    op = _production_ops(device)[kernel]
    eager = op()
    _warm(op)
    with compile_scope(True):
        compiled = op()
        cached = op()
    torch.testing.assert_close(compiled, eager, rtol=0.0, atol=2e-12)
    torch.testing.assert_close(cached, compiled, rtol=0.0, atol=2e-12)
