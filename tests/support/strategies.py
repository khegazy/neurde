# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hypothesis strategies for neurde's domain (tests/README.md rule 11).

The only module that defines strategies. Every strategy is bounded and finite, in
float64 unless asked otherwise, and names the physical admissibility it encodes so a
counterexample is a real one rather than a subnormal.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from hypothesis import assume
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from hypothesis_torch import tensor_strategy
from neurde.config.common.units import UNIT_SYSTEMS
from neurde.lattice.isometry import Isometry

FLOAT64 = torch.float64

LATTICE_NAMES = ("D1Q3", "D2Q9", "D2Q16", "D3Q27", "D3Q64")


def finite_floats(
    low: float, high: float, *, exclude_min: bool = False
) -> st.SearchStrategy[float]:
    """Finite, normal floats in ``[low, high]`` (no NaN, inf, or subnormals)."""
    return st.floats(
        min_value=low,
        max_value=high,
        allow_nan=False,
        allow_infinity=False,
        allow_subnormal=False,
        exclude_min=exclude_min,
    )


def lattice_values() -> st.SearchStrategy[float]:
    """
    A lattice value: zero, or a magnitude from 1e-100 to 1e4, of either sign.

    A conversion factor can be as small as ``1e-27`` (a pressure factor from a micro-scale
    water cavity), so a value above 1e-100 keeps the physical product ``value * factor``
    above 1e-127, far from the smallest normal double (2.2e-308). Below that the product
    goes subnormal, where a double has lost most of its mantissa and a multiply-then-divide
    round trip is off by whatever the underflow cost (4.5e-3 at a value of 2.7e-298), which
    no conversion can avoid: a lattice quantity is never that small.
    """
    return st.one_of(
        st.just(0.0),
        finite_floats(1e-100, 1e4),
        finite_floats(1e-100, 1e4).map(lambda magnitude: -magnitude),
    )


def dense_tensor(
    dtype: torch.dtype,
    shape: Sequence[int],
    elements: st.SearchStrategy[float],
) -> st.SearchStrategy[torch.Tensor]:
    """A strided CPU tensor (the library would otherwise also draw sparse layouts)."""
    return tensor_strategy(
        dtype=dtype,
        shape=tuple(shape),
        elements=elements,
        layout=torch.strided,
        device=torch.device("cpu"),
        requires_grad=False,
    )


def positive_tensor(
    shape: Sequence[int],
    *,
    low: float = 1e-3,
    high: float = 1e3,
    dtype: torch.dtype = FLOAT64,
) -> st.SearchStrategy[torch.Tensor]:
    """A strictly positive tensor: a density, a temperature, a population."""
    return dense_tensor(dtype, shape, finite_floats(low, high))


def densities(shape: Sequence[int]) -> st.SearchStrategy[torch.Tensor]:
    return positive_tensor(shape, low=1e-3, high=1e3)


def temperatures(
    shape: Sequence[int], *, low: float = 0.05, high: float = 0.95
) -> st.SearchStrategy[torch.Tensor]:
    """Flow temperatures inside the integer-link lattices' admissible window (0, 1)."""
    return positive_tensor(shape, low=low, high=high)


def velocities(
    shape: Sequence[int], *, u_max: float = 0.1
) -> st.SearchStrategy[torch.Tensor]:
    """Lattice-frame velocity components below the low-Mach accuracy bound."""
    return dense_tensor(FLOAT64, shape, finite_floats(-u_max, u_max))


def unit_systems() -> st.SearchStrategy[str]:
    """A named physical unit system."""
    return st.sampled_from(sorted(name for name in UNIT_SYSTEMS if name != "lattice"))


def characteristic_scales() -> st.SearchStrategy[dict[str, float]]:
    """The four base scales a unit table is built from, over a wide physical range."""
    scale = finite_floats(1e-6, 1e6)
    return st.fixed_dictionaries(
        {"mass": scale, "length": scale, "time": scale, "temperature": scale}
    )


def lattice_names() -> st.SearchStrategy[str]:
    return st.sampled_from(LATTICE_NAMES)


def integer_link_lattice_names() -> st.SearchStrategy[str]:
    """Lattices whose velocities are integer links (a solid wall can cut them)."""
    return st.sampled_from(("D1Q3", "D2Q9", "D3Q27"))


def spatial_dimensions() -> st.SearchStrategy[int]:
    return st.sampled_from((1, 2, 3))


def leading_axes() -> st.SearchStrategy[int]:
    """How many axes beyond the batch and the nodes lead the grid axes of a tensor: none
    for a scalar population, one for a vector one."""
    return st.integers(min_value=0, max_value=2)


def matrix_fields(dim: int, n: int = 3) -> st.SearchStrategy[torch.Tensor]:
    """A rank-2 field ``(2, dim, dim, n, n)`` of O(1) components, trace included."""
    return dense_tensor(FLOAT64, (2, dim, dim, n, n), finite_floats(-10.0, 10.0))


def signed_tensor(
    shape: Sequence[int], *, bound: float = 1.0
) -> st.SearchStrategy[torch.Tensor]:
    """A tensor of components in ``[-bound, bound]``: a potential, a perturbation."""
    return dense_tensor(FLOAT64, shape, finite_floats(-bound, bound))


def seeds() -> st.SearchStrategy[int]:
    """A generator seed, for a field whose shape depends on a parametrized lattice."""
    return st.integers(min_value=0, max_value=2**31 - 1)


def lattice_temperatures() -> st.SearchStrategy[float]:
    """A lattice temperature inside the integer-link lattices' window (0, 1)."""
    return finite_floats(0.1, 0.9)


def lattice_reference_temperatures() -> st.SearchStrategy[float]:
    """A lattice reference temperature theta_0 as the shipped velocity sets span it."""
    return finite_floats(0.1, 1.5)


def time_scales() -> st.SearchStrategy[float]:
    """A BGK relaxation time tau in (1/2, 2]: positive viscosity, inside stability."""
    return finite_floats(0.5, 2.0, exclude_min=True)


def transport_coefficients() -> st.SearchStrategy[float]:
    """A lattice transport coefficient (viscosity, resistivity) of a resolved flow."""
    return finite_floats(1e-4, 0.5)


def reynolds_numbers() -> st.SearchStrategy[float]:
    """A Reynolds number from creeping flow to a resolved turbulent one."""
    return finite_floats(1.0, 1e6)


def mach_numbers() -> st.SearchStrategy[float]:
    """A Mach number inside the weakly compressible regime."""
    return finite_floats(0.01, 0.5)


def power_of_two_scales() -> st.SearchStrategy[dict[str, float]]:
    """Base scales that are powers of two, so every derived factor is exact in
    float64."""
    exponent = st.integers(min_value=-6, max_value=6).map(lambda k: 2.0**k)
    return st.fixed_dictionaries(
        {
            "mass": exponent,
            "length": exponent,
            "time": exponent,
            "temperature": exponent,
        }
    )


@st.composite
def openlb_inputs(draw: st.DrawFn) -> dict[str, float]:
    """The inputs of an OpenLB-style unit converter: a resolved physical problem."""
    return {
        "resolution": draw(st.integers(min_value=16, max_value=1024)),
        "relaxation_time": draw(finite_floats(0.51, 2.5)),
        "char_length_p": draw(finite_floats(1e-3, 10.0)),
        "char_velocity_p": draw(finite_floats(1e-3, 10.0)),
        "phys_viscosity": draw(finite_floats(1e-6, 1e-2)),
        "phys_density": draw(finite_floats(0.1, 1000.0)),
    }


def grid_sizes() -> st.SearchStrategy[list[int]]:
    """A cell count per axis of a 1D, 2D or 3D domain: small, positive integers."""
    return st.lists(st.integers(min_value=1, max_value=512), min_size=1, max_size=3)


def resolutions() -> st.SearchStrategy[float]:
    """A cell width (or time step) in physical units, over six decades."""
    return finite_floats(1e-3, 1e3)


def custom_conversion_factors() -> st.SearchStrategy[dict[str, float]]:
    """The ``conversion_to_SI`` table of a custom unit system: the SI value of one
    custom length, time, mass and (absolute) temperature unit."""
    factor = finite_floats(1e-3, 1e3)
    return st.fixed_dictionaries(
        {"length": factor, "time": factor, "mass": factor, "temperature": factor}
    )


def molar_masses() -> st.SearchStrategy[float]:
    """A molar mass in whatever mass-per-mole the unit system counts, over six
    decades."""
    return finite_floats(1e-3, 1e3)


def specific_heat_ratios() -> st.SearchStrategy[float]:
    """A ratio of specific heats gamma in (1, 5/3]: from a polyatomic to a monatomic
    gas."""
    return finite_floats(1.0, 5.0 / 3.0, exclude_min=True)


@dataclass(frozen=True)
class FreestreamState:
    """A compressible freestream: its Mach number, gas and reference temperature."""

    mach: float
    specific_heat_ratio: float
    temperature: float


@st.composite
def freestream_states(draw: st.DrawFn) -> FreestreamState:
    """A freestream from low-subsonic to supersonic, in a lattice-frame gas."""
    return FreestreamState(
        mach=draw(finite_floats(0.01, 3.0)),
        specific_heat_ratio=draw(specific_heat_ratios()),
        temperature=draw(finite_floats(0.05, 2.0)),
    )


# --------------------------------------------------------------------------- #
# Frames and Hermite moments
# --------------------------------------------------------------------------- #
#
# Tensors below are filled from a drawn seed rather than element by element:
# a (1, 64, 3, n) moment field shrinks poorly one float at a time and dominates
# the cost of an example, while every value stays bounded, finite, float64.


def _uniform(
    generator: torch.Generator, shape: Sequence[int], low: float, high: float
) -> torch.Tensor:
    return low + (high - low) * torch.rand(
        tuple(shape), generator=generator, dtype=FLOAT64
    )


@dataclass(frozen=True)
class FramePair:
    """
    A source and destination frame ``(u, T)`` at *dim* velocity components.

    ``u_*`` is ``(1, dim, n)``, ``T_*`` is ``(1, 1, n)``; every temperature sits
    inside the window the Gauss-Hermite lattices (reference temperature 1) expand
    without order reduction.
    """

    dim: int
    u_src: torch.Tensor
    T_src: torch.Tensor
    u_dst: torch.Tensor
    T_dst: torch.Tensor


@st.composite
def frame_pairs(
    draw: st.DrawFn,
    *,
    dims: Sequence[int] = (1, 2, 3),
    n: int = 4,
    t_low: float = 0.8,
    t_high: float = 1.2,
    u_max: float = 0.3,
) -> FramePair:
    """A `FramePair` at a drawn dimension in *dims*, *n* columns of cells."""
    dim = draw(st.sampled_from(tuple(dims)))
    g = torch.Generator().manual_seed(draw(seeds()))
    return FramePair(
        dim=dim,
        u_src=_uniform(g, (1, dim, n), -u_max, u_max),
        T_src=_uniform(g, (1, 1, n), t_low, t_high),
        u_dst=_uniform(g, (1, dim, n), -u_max, u_max),
        T_dst=_uniform(g, (1, 1, n), t_low, t_high),
    )


@dataclass(frozen=True)
class PopulationSample:
    """Populations on the Gauss-Hermite lattice of ``frames.dim`` axes, and the
    frames."""

    populations: torch.Tensor
    frames: FramePair


@st.composite
def population_samples(
    draw: st.DrawFn,
    *,
    dims: Sequence[int] = (1, 2, 3),
    n: int = 4,
    t_low: float = 0.8,
    t_high: float = 1.2,
    u_max: float = 0.3,
) -> PopulationSample:
    """Positive populations ``(1, Q, n)`` weighted by the static weights of the Gauss-
    Hermite lattice of a drawn dimension, with a source and destination frame."""
    from tests.support.physics import gauss_hermite_lattice

    frames = draw(frame_pairs(dims=dims, n=n, t_low=t_low, t_high=t_high, u_max=u_max))
    lat = gauss_hermite_lattice(frames.dim)
    g = torch.Generator().manual_seed(draw(seeds()))
    weights = lat.static_weights.reshape(1, -1, 1)
    return PopulationSample(
        populations=_uniform(g, (1, lat.Q, n), 0.0, 1.0) * weights, frames=frames
    )


@dataclass(frozen=True)
class MomentSample:
    """Populations ``(1, Q, n)`` and per-population velocities ``(1, Q, dim, n)``."""

    dim: int
    populations: torch.Tensor
    velocities: torch.Tensor


@st.composite
def moment_samples(
    draw: st.DrawFn,
    *,
    dims: Sequence[int] = (1, 2, 3),
    n: int = 3,
    bound: float = 2.0,
) -> MomentSample:
    """A `MomentSample` on ``4**dim`` populations (the Gauss-Hermite lattice size)."""
    dim = draw(st.sampled_from(tuple(dims)))
    g = torch.Generator().manual_seed(draw(seeds()))
    q = 4**dim
    return MomentSample(
        dim=dim,
        populations=_uniform(g, (1, q, n), -bound, bound),
        velocities=_uniform(g, (1, q, dim, n), -bound, bound),
    )


def field_perturbations(
    shape: Sequence[int], *, amplitude: float = 0.05
) -> st.SearchStrategy[torch.Tensor]:
    """A symmetric perturbation of a population field of *shape*, filled from a drawn
    seed; components are bounded by *amplitude*."""
    return seeds().map(
        lambda seed: _uniform(
            torch.Generator().manual_seed(seed), shape, -amplitude, amplitude
        )
    )


@dataclass(frozen=True)
class FaceAxisDims:
    """The dimensions a face-normal pass is derived from."""

    spatial_dim: int
    velocity_dim: int
    normal_axis: int


@st.composite
def face_axis_dims(draw: st.DrawFn) -> FaceAxisDims:
    """A spatial dimension 1..3, a velocity dimension at least as large (up to 3), and a
    normal axis."""
    spatial_dim = draw(st.integers(min_value=1, max_value=3))
    return FaceAxisDims(
        spatial_dim=spatial_dim,
        velocity_dim=draw(st.integers(min_value=spatial_dim, max_value=3)),
        normal_axis=draw(st.integers(min_value=0, max_value=spatial_dim - 1)),
    )


@dataclass(frozen=True)
class StencilField:
    """A field of any rank and the axes a face-stencil operation runs along."""

    values: torch.Tensor
    axis: int
    tangent_axis: int | None
    width: int


@st.composite
def stencil_fields(
    draw: st.DrawFn,
    *,
    max_rank: int = 5,
    widths: Sequence[int] = (1, 2, 3),
    tangent: bool = False,
) -> StencilField:
    """A float64 field of rank 1..*max_rank* (each side 2..5), a normal axis, a stencil
    width from *widths*, and, with *tangent*, a second distinct axis (rank at least
    2)."""
    rank = draw(st.integers(min_value=2 if tangent else 1, max_value=max_rank))
    shape = tuple(draw(st.integers(min_value=2, max_value=5)) for _ in range(rank))
    axis = draw(st.integers(min_value=0, max_value=rank - 1))
    tangent_axis = (
        draw(st.sampled_from([a for a in range(rank) if a != axis]))
        if tangent
        else None
    )
    values = _uniform(torch.Generator().manual_seed(draw(seeds())), shape, -10.0, 10.0)
    return StencilField(
        values=values,
        axis=axis,
        tangent_axis=tangent_axis,
        width=draw(st.sampled_from(tuple(widths))),
    )


@st.composite
def face_canonical_layouts(draw: st.DrawFn) -> tuple[torch.Tensor, int, int]:
    """
    A ``(B, C, *spatial)`` field, its spatial rank and a face-normal storage dim.

    The storage dim is one of ``spatial_axis(a)`` for ``a < rank``, i.e. ``2 .. 1 + rank``.
    """
    rank = draw(st.integers(min_value=1, max_value=3))
    shape = (
        draw(st.integers(min_value=1, max_value=2)),
        draw(st.integers(min_value=1, max_value=3)),
        *(draw(st.integers(min_value=2, max_value=5)) for _ in range(rank)),
    )
    values = _uniform(torch.Generator().manual_seed(draw(seeds())), shape, -10.0, 10.0)
    return values, rank, draw(st.integers(min_value=2, max_value=1 + rank))


@st.composite
def spatial_field_layouts(draw: st.DrawFn) -> tuple[torch.Tensor, str]:
    """
    A field in one of the two layouts the trailing-Q engine packs, and its layout name.

    ``"populations"`` is ``(B, Q, *spatial)`` and ``"velocity"`` is ``(B, Q, D, *spatial)``
    with one to three spatial axes (``D`` at most three); ``Q`` runs up to 16 (a
    Gauss-Hermite D2Q16 set).
    """
    rank = draw(st.integers(min_value=1, max_value=3))
    layout = draw(st.sampled_from(("populations", "velocity")))
    spatial = tuple(draw(st.integers(min_value=1, max_value=4)) for _ in range(rank))
    lead = (
        draw(st.integers(min_value=1, max_value=2)),
        draw(st.sampled_from((3, 9, 16))),
    )
    extra = (
        (draw(st.integers(min_value=1, max_value=3)),) if layout == "velocity" else ()
    )
    values = _uniform(
        torch.Generator().manual_seed(draw(seeds())),
        (*lead, *extra, *spatial),
        -10.0,
        10.0,
    )
    return values, layout


@dataclass(frozen=True)
class FlowState:
    """
    A carrier and a velocity field on one spatial *shape*, batch of 2.

    ``density`` is ``(2, 1, *shape)`` in ``[0.7, 1.4]``; ``velocity`` is
    ``(2, len(shape), *shape)`` with components in ``[-0.3, 0.3]``: a state a weakly
    compressible law may be asked about.
    """

    shape: tuple[int, ...]
    density: torch.Tensor
    velocity: torch.Tensor


@st.composite
def flow_states(
    draw: st.DrawFn,
    *,
    dimensions: Sequence[int] = (2, 3),
    min_side: int = 2,
    max_side: int = 5,
    shape: Sequence[int] | None = None,
) -> FlowState:
    """A `FlowState` on *shape*, or on a spatial shape of one of *dimensions* axes, each
    *min_side*..*max_side* cells."""
    if shape is None:
        dimension = draw(st.sampled_from(tuple(dimensions)))
        shape = tuple(
            draw(st.integers(min_value=min_side, max_value=max_side))
            for _ in range(dimension)
        )
    shape = tuple(shape)
    dimension = len(shape)
    generator = torch.Generator().manual_seed(draw(seeds()))
    return FlowState(
        shape=shape,
        density=_uniform(generator, (2, 1, *shape), 0.7, 1.4),
        velocity=_uniform(generator, (2, dimension, *shape), -0.3, 0.3),
    )


@dataclass(frozen=True)
class LatticeShape:
    """A lattice name with a spatial *shape* of its dimension, to broadcast fields
    on."""

    name: str
    dimension: int
    shape: tuple[int, ...]


@st.composite
def lattice_shapes(
    draw: st.DrawFn,
    *,
    names: Sequence[str] = LATTICE_NAMES,
    max_rank: int = 3,
    max_side: int = 4,
) -> LatticeShape:
    """
    A lattice from *names* and a spatial shape of rank ``0..max_rank`` (each side
    1..*max_side*), the rank a field laid on that lattice may have.
    """
    name = draw(st.sampled_from(tuple(names)))
    dimension = int(name[1])
    rank = draw(st.integers(min_value=0, max_value=max_rank))
    shape = tuple(
        draw(st.integers(min_value=1, max_value=max_side)) for _ in range(rank)
    )
    return LatticeShape(name=name, dimension=dimension, shape=shape)


def monomial_exponents(
    dimension: int, *, max_degree: int = 7
) -> st.SearchStrategy[tuple[int, ...]]:
    """Per-axis exponents ``(a_1, ..., a_D)``, each in ``0..max_degree``: one
    monomial."""
    return st.tuples(*[st.integers(min_value=0, max_value=max_degree)] * dimension)


# ---- rollout files and the simulation bookkeeping around them -------------------------


def disk_path_keys() -> st.SearchStrategy[tuple[str, str]]:
    """A ``(source partition, variable name)`` pair as the rollout layout maps them."""
    from neurde.fields.constants import CATALOG_PARTITIONS, TIME_KEYS

    names = st.text(
        alphabet=st.characters(min_codepoint=ord("a"), max_codepoint=ord("z")),
        min_size=1,
        max_size=8,
    ).filter(lambda name: name not in TIME_KEYS)
    return st.tuples(st.sampled_from(sorted(CATALOG_PARTITIONS)), names)


def save_cadences(*, maximum: int = 5) -> st.SearchStrategy[int]:
    """``io.save_every_n``: how many accepted steps apart frames are written."""
    return st.integers(min_value=1, max_value=maximum)


@st.composite
def save_bursts(draw: st.DrawFn, *, maximum: int = 5) -> tuple[int, int]:
    """``(io.save_every_n, io.save_burst)``: a cadence of at least 2, and a burst that
    fits in it."""
    every_n = draw(st.integers(min_value=2, max_value=maximum))
    return every_n, draw(st.integers(min_value=1, max_value=every_n))


def compression_codecs() -> st.SearchStrategy[dict[str, str | int | bool]]:
    """The ``io:`` settings of each compression codec the HDF5 writer accepts: none,
    gzip, and blosc2 with zstd or lz4."""
    return st.sampled_from(
        [
            {},
            {"compression": "gzip", "compression_level": 4},
            {"compression": "blosc2", "blosc2_cname": "zstd", "compression_level": 3},
            {"compression": "blosc2", "blosc2_cname": "lz4", "compression_level": 3},
        ]
    )


def record_length_requests() -> st.SearchStrategy[tuple[int, int, int]]:
    """``(needed, current, cap)`` time slots of an adaptive rollout's record length."""
    return st.tuples(
        st.integers(min_value=1, max_value=10**7),
        st.integers(min_value=1, max_value=10**7),
        st.integers(min_value=1, max_value=10**7),
    )


def flop_amounts() -> st.SearchStrategy[list[tuple[str, int]]]:
    """``(component, flops)`` additions as a rollout's components report them."""
    return st.lists(
        st.tuples(
            st.sampled_from(
                ["collision", "collision/entropic_newton", "equilibrium/F"]
            ),
            st.integers(min_value=0, max_value=10**12),
        ),
        max_size=12,
    )


@st.composite
def frame_stacks(draw: st.DrawFn) -> list[np.ndarray]:
    """Time frames ``(C, *spatial)`` of one field, each of the same shape, 1 to 6 of
    them."""
    channels = draw(st.integers(min_value=1, max_value=3))
    spatial = tuple(draw(st.lists(st.integers(1, 4), min_size=1, max_size=3)))
    count = draw(st.integers(min_value=1, max_value=6))
    return [
        np.full((channels, *spatial), float(index), dtype=np.float64)
        for index in range(count)
    ]


def step_counts(*, minimum: int = 1, maximum: int = 10) -> st.SearchStrategy[int]:
    """A count of rollout steps (or a time stride, or a step index) in ``[minimum,
    maximum]``."""
    return st.integers(min_value=minimum, max_value=maximum)


def step_count_lists(
    *, minimum: int = 1, maximum: int = 40, max_size: int = 4
) -> st.SearchStrategy[list[int]]:
    """Non-empty sequences of step counts, e.g. the lengths a time axis is grown
    through."""
    return st.lists(
        step_counts(minimum=minimum, maximum=maximum), min_size=1, max_size=max_size
    )


def switches() -> st.SearchStrategy[bool]:
    """An on/off option of an IO configuration."""
    return st.booleans()


# ---- config payloads: what a hand-written block or a CLI override is made of -------------


_JSON_SCALARS = st.one_of(
    st.integers(min_value=-(10**6), max_value=10**6),
    finite_floats(-1e6, 1e6),
    st.booleans(),
    st.text(alphabet="abcdefgh", min_size=0, max_size=5),
)
_KEYS = st.text(alphabet="abcdefgh", min_size=1, max_size=4)


def _with_none_leaves(draw: st.DrawFn, value: object) -> object:
    """*value* with ``None`` entries added to every dict and list in it."""
    if isinstance(value, dict):
        noisy = {key: _with_none_leaves(draw, item) for key, item in value.items()}
        for extra in draw(st.lists(_KEYS, max_size=2, unique=True)):
            noisy.setdefault(f"none_{extra}", None)
        return noisy
    if isinstance(value, list):
        noisy_items = [_with_none_leaves(draw, item) for item in value]
        if draw(st.booleans()):
            noisy_items.insert(draw(st.integers(0, len(noisy_items))), None)
        return noisy_items
    return value


@st.composite
def none_leaf_payloads(draw: st.DrawFn) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    ``(clean, noisy)``: a nested config payload (dicts, lists and scalars, none of them
    ``None``) and the same payload with ``None`` leaves added at every depth.

    The two spell one configuration: an option left absent and the same option stated
    as ``null``.
    """
    tree = st.recursive(
        _JSON_SCALARS,
        lambda children: st.one_of(
            st.lists(children, max_size=3),
            st.dictionaries(_KEYS, children, max_size=3),
        ),
        max_leaves=8,
    )
    clean = draw(st.dictionaries(_KEYS, tree, min_size=1, max_size=3))
    noisy = _with_none_leaves(draw, clean)
    assert isinstance(noisy, dict)
    return clean, noisy


_FACE_TYPES = ("neuman", "reflective", "outflow")


@st.composite
def bc_payloads(draw: st.DrawFn) -> dict[str, object]:
    """A case ``boundary_conditions`` block: explicit ``Periodic`` axes, per-axis faces
    (``low`` / ``high``, each with a type), or both on disjoint axes."""
    axes = draw(st.permutations(["x", "y", "z"]))
    periodic_count = draw(st.integers(min_value=0, max_value=3))
    payload: dict[str, object] = {}
    if periodic_count:
        payload["Periodic"] = {"axes": list(axes[:periodic_count])}
    for axis in axes[periodic_count:]:
        payload[axis] = {
            side: {"type": draw(st.sampled_from(_FACE_TYPES))}
            for side in ("low", "high")
        }
    if not payload:
        payload["Periodic"] = {"axes": ["x"]}
    return payload


_OVERRIDE_VALUES: dict[str, st.SearchStrategy[object]] = {
    "case.discretization.temporal.grid": st.integers(1, 50),
    "task.train.dataset.batch_size": st.integers(1, 16),
    "task.train.loop.max_steps": st.integers(1, 100),
    "optimizer.lr": st.sampled_from([1e-4, 5e-4, 1e-3]),
    "runtime_logging.every_n": st.integers(0, 20),
}


@st.composite
def override_lists(draw: st.DrawFn) -> list[str]:
    """A CLI override list for ``testing/minimal`` + ``train_solver``: some of the user-
    facing dot overrides (the ones that need a ``+`` or ``++`` prefix to reach Hydra,
    and a plain one), each key once, in any order."""
    keys = draw(
        st.lists(st.sampled_from(sorted(_OVERRIDE_VALUES)), unique=True, max_size=4)
    )
    return [f"{key}={draw(_OVERRIDE_VALUES[key])}" for key in keys]


@st.composite
def discretization_attrs(draw: st.DrawFn) -> dict[str, object]:
    """The ``discretization`` block a rollout file stamps: provided spatial grid,
    resolution and unit; provided temporal grid, resolution and unit."""
    rank = draw(st.integers(min_value=1, max_value=3))
    units = st.sampled_from(["m", "cm", "-", "s", "ms"])
    return {
        "spatial": {
            "grid": draw(st.lists(st.integers(2, 64), min_size=rank, max_size=rank)),
            "resolution": draw(resolutions()),
            "unit": draw(units),
        },
        "temporal": {
            "grid": draw(st.integers(1, 1000)),
            "resolution": draw(resolutions()),
            "unit": draw(units),
        },
    }


@dataclass(frozen=True)
class LinearTrackSpec:
    """A linear runtime-control track: ``y0`` at ``t0`` to ``y1`` at ``t1`` (equal-length vectors)."""

    t0: float
    t1: float
    y0: tuple[float, ...]
    y1: tuple[float, ...]


@st.composite
def linear_track_specs(draw: st.DrawFn) -> LinearTrackSpec:
    """A ramp of 1..3 components over a window ``t0 < t1``, bounded values."""
    components = draw(st.integers(min_value=1, max_value=3))
    values = st.lists(
        finite_floats(-10.0, 10.0), min_size=components, max_size=components
    )
    t0 = draw(finite_floats(-10.0, 10.0))
    width = draw(finite_floats(0.5, 10.0))
    return LinearTrackSpec(
        t0=t0, t1=t0 + width, y0=tuple(draw(values)), y1=tuple(draw(values))
    )


@dataclass(frozen=True)
class SineTrackSpec:
    """A sine track ``center + amp * sin(omega * x + phase)``; amp and center per
    component."""

    amp: tuple[float, ...]
    omega: float
    center: tuple[float, ...]
    phase: float


@st.composite
def sine_track_specs(draw: st.DrawFn) -> SineTrackSpec:
    """A sine of 1..3 components with a positive angular frequency."""
    components = draw(st.integers(min_value=1, max_value=3))
    values = st.lists(
        finite_floats(-10.0, 10.0), min_size=components, max_size=components
    )
    return SineTrackSpec(
        amp=tuple(draw(values)),
        omega=draw(finite_floats(0.1, 5.0)),
        center=tuple(draw(values)),
        phase=draw(finite_floats(-3.0, 3.0)),
    )


@st.composite
def piecewise_track_knots(draw: st.DrawFn) -> tuple[tuple[float, float], ...]:
    """Two to five ``(x, y)`` knots at strictly increasing, well-separated ``x``."""
    steps = draw(st.lists(finite_floats(0.5, 5.0), min_size=1, max_size=4))
    x = draw(finite_floats(-10.0, 10.0))
    knots = [(x, draw(finite_floats(-10.0, 10.0)))]
    for step in steps:
        x += step
        knots.append((x, draw(finite_floats(-10.0, 10.0))))
    return tuple(knots)


@dataclass(frozen=True)
class DDTiling:
    """A global grid, the process mesh that cuts it, and whether the box is periodic."""

    global_grid: tuple[int, ...]
    mesh_shape: tuple[int, ...]
    periodic: bool

    @property
    def world_size(self) -> int:
        """Number of ranks of the mesh."""
        return math.prod(self.mesh_shape)


@st.composite
def dd_tilings(draw: st.DrawFn) -> DDTiling:
    """
    A 1-3 D grid cut by a mesh of at most 12 ranks, every rank owning at least one cell.

    Grids are not divisible by the mesh in general: the remainder cells are part of
    what a tiling has to place exactly once.
    """
    rank = draw(st.integers(min_value=1, max_value=3))
    mesh = tuple(draw(st.integers(min_value=1, max_value=3)) for _ in range(rank))
    assume(math.prod(mesh) <= 12)
    grid = tuple(draw(st.integers(min_value=size, max_value=size + 9)) for size in mesh)
    return DDTiling(global_grid=grid, mesh_shape=mesh, periodic=draw(st.booleans()))


@st.composite
def component_vectors(draw: st.DrawFn) -> tuple[float, ...]:
    """A track sample of 1..3 components: one value per spatial axis it drives."""
    return tuple(draw(st.lists(finite_floats(-100.0, 100.0), min_size=1, max_size=3)))


@dataclass(frozen=True)
class FFTAxisMode:
    """A mode index ``k`` on an FFT-ordered axis of length ``n``."""

    n: int
    k: int


@st.composite
def fft_axis_modes(draw: st.DrawFn) -> FFTAxisMode:
    """An axis of 2..64 points and one of its modes."""
    n = draw(st.integers(min_value=2, max_value=64))
    return FFTAxisMode(n=n, k=draw(st.integers(min_value=0, max_value=n - 1)))


@dataclass(frozen=True)
class GridIndex:
    """A cell index inside a grid of 1-3 axes."""

    shape: tuple[int, ...]
    index: tuple[int, ...]


@st.composite
def grid_indices(draw: st.DrawFn) -> GridIndex:
    """A grid of 1..3 axes of 1..8 cells and one cell of it."""
    shape = tuple(
        draw(st.integers(min_value=1, max_value=8))
        for _ in range(draw(st.integers(min_value=1, max_value=3)))
    )
    index = tuple(draw(st.integers(min_value=0, max_value=n - 1)) for n in shape)
    return GridIndex(shape=shape, index=index)


@dataclass(frozen=True)
class HaloTile:
    """The local width of a decomposed axis and the halo cells padded on each side."""

    width: int
    halo: int


@st.composite
def halo_tiles(draw: st.DrawFn) -> HaloTile:
    """A brick of 3..12 cells along the cut and a halo of 1 or 2 cells (never wider)."""
    return HaloTile(
        width=draw(st.integers(min_value=3, max_value=12)),
        halo=draw(st.integers(min_value=1, max_value=2)),
    )


@dataclass(frozen=True)
class SamplerDraw:
    """The state a training sampler is replayed from: a seed, an epoch, an offset into it, and the rank."""

    seed: int
    epoch: int
    offset: int
    world_size: int
    rank: int


@st.composite
def sampler_draws(draw: st.DrawFn, *, samples: int) -> SamplerDraw:
    """A replay state over a dataset of *samples* items, with 1..3 ranks."""
    world_size = draw(st.integers(min_value=1, max_value=3))
    return SamplerDraw(
        seed=draw(st.integers(min_value=0, max_value=10_000)),
        epoch=draw(st.integers(min_value=0, max_value=20)),
        offset=draw(st.integers(min_value=0, max_value=samples // world_size)),
        world_size=world_size,
        rank=draw(st.integers(min_value=0, max_value=world_size - 1)),
    )


# ---- training: checkpoints, horizons, curricula, budgets ---------------------------------


@st.composite
def checkpoint_names(draw: st.DrawFn) -> list[tuple[str, int]]:
    """Distinct ``(kind, step)`` checkpoint files of a run directory (at least one)."""
    return draw(
        st.lists(
            st.tuples(
                st.sampled_from(["optimal", "latest", "milestone"]),
                st.integers(min_value=0, max_value=10**5),
            ),
            min_size=1,
            max_size=8,
            unique=True,
        )
    )


@dataclass(frozen=True)
class StageTable:
    """An explicit curriculum: rollout lengths and the epoch budget of all but the last."""

    pred_lengths: list[int]
    n_epochs: list[int]


@st.composite
def curriculum_stage_tables(draw: st.DrawFn) -> StageTable:
    """Strictly increasing horizons (1 to 4 stages) with a budget for every stage but
    the last."""
    lengths = draw(
        st.lists(
            st.integers(min_value=1, max_value=50),
            min_size=1,
            max_size=4,
            unique=True,
        ).map(sorted)
    )
    budgets = draw(
        st.lists(
            st.integers(min_value=1, max_value=4),
            min_size=len(lengths) - 1,
            max_size=len(lengths) - 1,
        )
    )
    return StageTable(pred_lengths=lengths, n_epochs=budgets)


@dataclass(frozen=True)
class TargetHorizon:
    """An input frame and the strictly increasing relative offsets of its targets."""

    input_time_index: int
    relative: list[int]


@st.composite
def target_horizons(draw: st.DrawFn) -> TargetHorizon:
    """One to eight targets at distinct steps ahead of an input frame (offsets >= 1)."""
    offsets = draw(
        st.lists(
            st.integers(min_value=1, max_value=30),
            min_size=1,
            max_size=8,
            unique=True,
        ).map(sorted)
    )
    return TargetHorizon(
        input_time_index=draw(st.integers(min_value=0, max_value=40)),
        relative=offsets,
    )


@dataclass(frozen=True)
class SamplingSpec:
    """A dataset's horizon: its length, how many steps it supervises, and their
    spacing."""

    pred_length: int
    n_targets: int | None
    temporal_sampling: Literal["linear", "logarithmic"]


@st.composite
def sampling_specs(draw: st.DrawFn) -> SamplingSpec:
    pred_length = draw(st.integers(min_value=1, max_value=12))
    return SamplingSpec(
        pred_length=pred_length,
        n_targets=draw(st.none() | st.integers(min_value=1, max_value=pred_length + 2)),
        temporal_sampling=draw(st.sampled_from(["linear", "logarithmic"])),
    )


@dataclass(frozen=True)
class MemoryBudget:
    """What the device has free, what one forward step costs, and the batch to split."""

    batch_size: int
    forward_mem_unit: float
    free_memory: float


@st.composite
def memory_budgets(draw: st.DrawFn) -> MemoryBudget:
    return MemoryBudget(
        batch_size=draw(st.integers(min_value=1, max_value=32)),
        forward_mem_unit=draw(finite_floats(1e-9, 1e3)),
        free_memory=draw(finite_floats(1e-6, 1e3)),
    )


def gradient_scales() -> st.SearchStrategy[float]:
    """The magnitude a gradient is scaled to before clipping, from vanishing to
    exploding."""
    return finite_floats(1e-6, 1e6)


def metric_terms() -> st.SearchStrategy[tuple[str, dict[str, object]]]:
    """A loss term name with the params it needs, each of which is zero on equal
    fields."""
    return st.sampled_from(
        [
            ("mse", {}),
            ("l1", {}),
            ("relative_mse", {}),
            ("relative_l2", {}),
            ("relative_kinetic_energy", {}),
            ("shell_energy_low_k", {"params": {"max_shell": 3}}),
            ("shell_energy_high_k_excess", {"params": {"min_shell": 3}}),
        ]
    )


def cadence_periods() -> st.SearchStrategy[int]:
    """A logging period in steps (0 turns the cadence off)."""
    return st.integers(min_value=0, max_value=50)


def global_steps() -> st.SearchStrategy[int]:
    """A training step count."""
    return st.integers(min_value=0, max_value=500)


# ---- data: coarse graining, datasets, error norms ----------------------------------


@dataclass(frozen=True)
class PeriodicField:
    """
    A rollout-shaped field ``(1, 1, T, *spatial)`` on a periodic box, with the box
    filter that coarsens it and a translation by whole coarse cells.

    ``spatial`` is ``spatial_factors * coarse_shape`` and ``T`` is ``temporal_factor``
    times a whole number of coarse frames, so the box filter tiles it exactly;
    ``coarse_shifts`` are translations in coarse cells (``factor`` fine cells each).
    """

    values: np.ndarray
    spatial_factors: list[int]
    temporal_factor: int
    coarse_shifts: list[int]


@st.composite
def periodic_fields(draw: st.DrawFn) -> PeriodicField:
    """A bounded 1-3 D periodic field that the box filter tiles exactly."""
    rank = draw(st.integers(min_value=1, max_value=3))
    factors = [draw(st.integers(min_value=1, max_value=3)) for _ in range(rank)]
    coarse = [draw(st.integers(min_value=2, max_value=4)) for _ in range(rank)]
    temporal_factor = draw(st.integers(min_value=1, max_value=3))
    frames = draw(st.integers(min_value=1, max_value=3)) * temporal_factor
    shape = (1, 1, frames, *(f * c for f, c in zip(factors, coarse, strict=True)))
    # A 3-D draw is ~15k cells: more than a Hypothesis list can generate, so the field
    # is an array whose unfilled cells default to zero.
    values = draw(
        hnp.arrays(
            np.float64,
            shape,
            elements=finite_floats(-1e3, 1e3),
            fill=st.just(0.0),
        )
    )
    shifts = [draw(st.integers(min_value=0, max_value=c - 1)) for c in coarse]
    return PeriodicField(values, factors, temporal_factor, shifts)


@dataclass(frozen=True)
class WindowSpec:
    """A time axis to split: its length, the temporal factor, the batch."""

    n_time: int
    temporal_factor: int
    max_fine_times: int


@st.composite
def window_specs(draw: st.DrawFn) -> WindowSpec:
    """A time axis of 1-2000 frames and a temporal factor of 1-12."""
    return WindowSpec(
        n_time=draw(st.integers(min_value=1, max_value=2000)),
        temporal_factor=draw(st.integers(min_value=1, max_value=12)),
        max_fine_times=draw(st.integers(min_value=1, max_value=400)),
    )


@dataclass(frozen=True)
class BrickLayout:
    """A fine grid, a rank mesh over it and the coarsen factor of each axis."""

    global_spatial: list[int]
    mesh_shape: list[int]
    factors: list[int]


@st.composite
def brick_layouts(draw: st.DrawFn) -> BrickLayout:
    """A 1-3 D grid whose coarse cells outnumber the ranks along every axis."""
    rank = draw(st.integers(min_value=1, max_value=3))
    mesh = [draw(st.integers(min_value=1, max_value=4)) for _ in range(rank)]
    factors = [draw(st.integers(min_value=1, max_value=4)) for _ in range(rank)]
    coarse = [
        draw(st.integers(min_value=parts, max_value=parts + 12)) for parts in mesh
    ]
    grid = [n * f for n, f in zip(coarse, factors, strict=True)]
    return BrickLayout(grid, mesh, factors)


def coarse_grain_settings() -> st.SearchStrategy[dict[str, object]]:
    """
    The scalar settings of a coarse-graining config (no paths), each valid on its own.

    Keys are the config's field names; the ``io`` block is left at its default.
    """
    name = st.sampled_from(["F", "Feq", "density", "velocity", "F_collided"])
    return st.fixed_dictionaries(
        {
            "datasets": st.just("all") | st.lists(name, min_size=1, unique=True),
            "ignore_datasets": st.lists(name, unique=True),
            "targets_spatial": st.lists(
                st.integers(min_value=1, max_value=256), min_size=1, max_size=3
            ),
            "temporal_factor": st.just("auto") | st.integers(min_value=1, max_value=16),
            "filter": st.sampled_from(["box", "spectral_cutoff"]),
            "vorticity": st.sampled_from(
                ["auto", "spectral", "finite_difference", "none"]
            ),
            "scheduler": st.sampled_from(["sync", "threads"]),
            "time_method": st.sampled_from(["last", "mean", "center"]),
            "skip_existing": st.booleans(),
            "tier_layout": st.just("flat"),
        }
    )


def norm_tensors() -> st.SearchStrategy[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
]:
    """Three fields of one shape with components in ``[-10, 10]``: a, b, c of a norm."""
    field = signed_tensor((3, 5), bound=10.0)
    return st.tuples(field, field, field)


@dataclass(frozen=True)
class WorkerStream:
    """A sample stream read by *num_workers* loader workers from sample *offset* on."""

    num_workers: int
    per_worker: int
    offset: int


@st.composite
def worker_streams(draw: st.DrawFn) -> WorkerStream:
    """One to four workers, each read one to five samples deep, resumed at 0-40."""
    return WorkerStream(
        num_workers=draw(st.integers(min_value=1, max_value=4)),
        per_worker=draw(st.integers(min_value=1, max_value=5)),
        offset=draw(st.integers(min_value=0, max_value=40)),
    )


def uniform_bounds() -> st.SearchStrategy[tuple[float, float]]:
    """``(low, high)`` of a uniform system parameter, ``low < high``, over four
    decades."""
    return st.tuples(finite_floats(1e-2, 1e2), finite_floats(1e-2, 1e2)).filter(
        lambda bounds: bounds[0] < bounds[1]
    )


def sample_batch_sizes() -> st.SearchStrategy[int]:
    """How many samples a synthetic batch draws at once."""
    return st.integers(min_value=1, max_value=64)


@st.composite
def isometries(draw: st.DrawFn, *, rank: int, extent: int = 6) -> Isometry:
    """An element of the symmetry group of a periodic box of *rank* axes of *extent*
    cells: a signed permutation of the axes and a shift along each."""
    return Isometry(
        axes=tuple(draw(st.permutations(range(rank)))),
        signs=tuple(draw(st.sampled_from((1, -1))) for _ in range(rank)),
        shifts=tuple(draw(st.integers(0, extent - 1)) for _ in range(rank)),
    )


@dataclass(frozen=True)
class PopulationMove:
    """A velocity set, an isometry of its box and a seed for a population field."""

    lattice: str
    isometry: Isometry
    seed: int


@st.composite
def population_moves(draw: st.DrawFn) -> PopulationMove:
    """A set with symmetric nodes (``D2Q9``, ``D2Q16``, ``D3Q27``) and an isometry of
    the box of its dimension, on 6 cells per axis."""
    name = draw(st.sampled_from(("D2Q9", "D2Q16", "D3Q27")))
    return PopulationMove(
        lattice=name,
        isometry=draw(isometries(rank=int(name[1]))),
        seed=draw(seeds()),
    )


@dataclass(frozen=True)
class TransferCase:
    """A field to transfer between AMR levels: its seed, dimension and refinement ratio."""

    seed: int
    dim: int
    ratio: int


@st.composite
def transfer_cases(draw: st.DrawFn) -> TransferCase:
    """A random field on a grid of one to three dimensions, refined by two to four."""
    return TransferCase(
        seed=draw(st.integers(0, 10_000)),
        dim=draw(st.integers(1, 3)),
        ratio=draw(st.integers(2, 4)),
    )
