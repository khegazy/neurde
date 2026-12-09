# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``torch.compile`` switch, options and cache for the kernels of a run.

A kernel asks :func:`compile_enabled` which path to take. A step turns the answer on for
its length with :func:`compile_scope`. A free tensor function has no run to ask. The
same kernel also runs with other shapes outside a step, in seeding and in diagnostics. A
graph for each shape there would only cost compiles.

This module serves the kernels inside a model. Which part of a model compiles whole,
such as a solver's step or a learned core, is the layout in :mod:`neurde.solver.compile`.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, MutableMapping
from contextlib import contextmanager
from functools import partial
from types import MethodType
from typing import Any, cast

import torch

_compile_enabled = False


def compile_enabled() -> bool:
    """
    Tell whether kernels take their ``torch.compile`` path.

    Returns:
        True inside a :func:`compile_scope` that enabled the compiled path.
    """
    return _compile_enabled


@contextmanager
def compile_scope(enabled: bool) -> Generator[None]:
    """
    Turn the compiled kernel path on or off for the length of a block.

    An enabled scope also raises the Dynamo recompile limit to at least 24. Both
    settings return to their prior values on exit.

    Args:
        enabled: True for the compiled kernel path, false for the eager one.

    Yields:
        None. The block runs with the chosen path.
    """
    global _compile_enabled
    import torch._dynamo as dynamo

    prior = _compile_enabled
    prior_limit = dynamo.config.recompile_limit
    _compile_enabled = enabled
    if enabled:
        # A run compiles a kernel per exponent table (moments, Hermite
        # reconstruction, Grad cascade) and per shape. ``torch.compile`` shares one
        # Dynamo trampoline (``external_utils.inner``), so distinct codegen'd kernels
        # still share one recompile bucket.
        dynamo.config.recompile_limit = max(prior_limit, 24)  # ty: ignore[invalid-assignment]
    try:
        yield
    finally:
        _compile_enabled = prior
        dynamo.config.recompile_limit = prior_limit


# ``compile_kwargs`` are ``torch.compile``'s ten keywords, passed through unchanged.
def apply_torch_compile[F: Callable[..., Any]](
    fn: F,
    *,
    enabled: bool,
    capture_scalar_outputs: bool = False,
    **compile_kwargs: Any,  # noqa: ANN401
) -> F:
    """
    Return a function, or its ``torch.compile`` when enabled.

    Inductor's comprehensive padding is off. It pads the channel stride of a 4-D CUDA
    buffer whose plane is not a multiple of 8 elements. One such plane is 40 x 161 faces
    on the double Mach reflection grid. A fused kernel of the face pass (the observable
    correction) reads the second channel of such buffers at the unpadded offset. This
    happens in PyTorch 2.14.1 and only at those shapes. The result is a wrong momentum
    correction, and a compiled rollout 0.46 away from the eager one after one step.
    Padding is a layout optimisation for alignment. The wrong answer costs more than it
    gains.

    ``combo_kernels`` merges the independent pointwise and reduction kernels that a
    graph launches side by side into one launch each. The compiled steps are bound by
    kernel launches (about 850 per ``sod`` step, 40 % GPU busy). Merging takes the
    compiled ``sod`` step from 5.8 to 5.2 ms. It is an experimental Inductor option. The
    compiled-against-eager tests and the cold-cache GPU check cover it.

    A caller's ``options`` override these two settings. ``fullgraph`` defaults to False.

    Args:
        fn: The function to compile.
        enabled: If false, the function returns *fn* unchanged.
        capture_scalar_outputs: If true, Dynamo's ``capture_scalar_outputs`` is on while
            ``torch.compile`` runs and returns to its prior value after.
        **compile_kwargs: Keywords of ``torch.compile``, passed through. A given
            ``options`` dict merges over the two settings above.

    Returns:
        *fn* when not enabled, otherwise the compiled function.
    """
    if not enabled:
        return fn
    kwargs = dict(compile_kwargs)
    kwargs.setdefault("fullgraph", False)
    kwargs["options"] = {
        "comprehensive_padding": False,
        "combo_kernels": True,
        **kwargs.get("options", {}),
    }
    if capture_scalar_outputs:
        import torch._dynamo as dynamo

        prior = dynamo.config.capture_scalar_outputs
        dynamo.config.capture_scalar_outputs = True
        try:
            return cast("F", torch.compile(fn, **kwargs))
        finally:
            dynamo.config.capture_scalar_outputs = prior
    return cast("F", torch.compile(fn, **kwargs))


def cached_compiled[K](
    cache: MutableMapping[K, Callable[..., Any]],
    key: K,
    make: Callable[[], Callable[..., Any]],
    **compile_kwargs: Any,  # noqa: ANN401
) -> Callable[..., Any]:
    """
    Return the ``torch.compile`` of ``make()``, cached under a key.

    While Dynamo traces, a nested compile inlines into the trace and returns the plain
    function. The function then returns that plain function and does not cache it. A
    cached plain function would run every later eager call uncompiled.

    Args:
        cache: The mapping that holds the compiled functions. The caller owns it.
        key: The cache key.
        make: Factory of the function to compile. The function calls it on a cache miss.
        **compile_kwargs: Keywords of ``torch.compile``, passed to
            :func:`apply_torch_compile`.

    Returns:
        The compiled function, or the plain function while Dynamo traces.
    """
    fn = cache.get(key)
    if fn is None:
        if torch.compiler.is_compiling():
            return make()
        fn = cache[key] = apply_torch_compile(make(), enabled=True, **compile_kwargs)
    return fn


fused_cache: dict[Callable[..., Any], Callable[..., Any]] = {}


def fused[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """
    Return a function, or its cached compile when :func:`compile_enabled`.

    Use it for a function of tensors whose shape is no reason to compile again. An
    obstacle's node count and a solve's cell count are such shapes. The graph takes
    dynamic shapes. The arithmetic can be a few small ops over many cells and bound by
    launches. Then the compiled graph is one kernel
    (:mod:`neurde.equilibrium_closures.numeric.maxent_solve`).

    Args:
        fn: A function of tensors.

    Returns:
        *fn* when the compiled path is off, otherwise its compile with dynamic shapes,
        cached in ``fused_cache``.
    """
    if not compile_enabled():
        return fn
    return cast(
        "Callable[P, R]", cached_compiled(fused_cache, fn, lambda: fn, dynamic=True)
    )


method_cache: dict[Callable[..., object], Callable[..., object]] = {}


def compiled_method[**P, R](method: Callable[P, R]) -> Callable[P, R]:
    """
    Return a method, or when the compiled path is on, its cached compile.

    Use it for a method that is a function of tensors and of objects that stay put. The
    solver and the context of the face pass are such objects. The graph guards on those
    objects. A method that reads an object built afresh each call recompiles. A method
    whose answer depends on mutable Python state recompiles too. The cache holds one
    compile for each function, and the instance is an argument.

    Args:
        method: A bound method.

    Returns:
        *method* when the compiled path is off, otherwise the bound method run through a
        cached ``torch.compile`` of its function.
    """
    if not compile_enabled():
        return method
    assert isinstance(method, MethodType)
    function = method.__func__
    compiled = method_cache.get(function)
    if compiled is None:
        compiled = method_cache[function] = apply_torch_compile(function, enabled=True)
    return cast(Callable[P, R], partial(compiled, method.__self__))
