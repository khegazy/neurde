# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`FixedFrameMap` (`neurde/solver/finite_volume/populations/frames.py`): the frame map of the fixed
gauge, and the cell reframe built on it, built here from a `Kinetics` with no solver.

What is pinned: the map is the identity, and a stencil moves the populations
themselves; the reframe moves no population, leaves the observables its populations
conserve (with the staged force shift added) and pins the velocity channels that have
no spatial axis.
"""

from __future__ import annotations

import torch
from neurde.fields import Fields
from neurde.kinetic.contracts import GradPopulationContract
from neurde.solver.finite_volume.populations.frames import FixedFrameMap
from neurde.solver.finite_volume.populations.kinetics import ForceShift, Kinetics
from tests.support.finite_volume import finite_volume_kinetics
from torch import Tensor

GAS = {
    "prandtl": 0.71,
    "specific_heat_ratio": 1.4,
    "dynamic_viscosity": 0.1,
    "R_specific": 1.0,
}
SPATIAL = (3, 2)
LABELS = ("ft", "gt")


def _kinetics() -> Kinetics:
    """
    A compressible-fluid `Kinetics` on D2Q16.

    Its components are the physics' own equilibria [@Kallikounis2022, Eqs. 10-11].
    """
    return finite_volume_kinetics(parameters=GAS)


def _frames(
    kinetics: Kinetics | None = None, *, pinned: tuple[int, ...] = ()
) -> FixedFrameMap:
    kinetics = kinetics or _kinetics()
    return FixedFrameMap(kinetics.numeric, kinetics, pinned)


def _observables(kinetics: Kinetics) -> tuple[Tensor, Tensor, Tensor]:
    """A density, a velocity and a temperature field, ``(1, 1|2, *SPATIAL)``."""
    dtype = kinetics.numeric.dtype
    generator = torch.Generator().manual_seed(7)
    rho = 0.5 + torch.rand((1, 1, *SPATIAL), generator=generator, dtype=dtype)
    u = 0.3 * torch.randn((1, 2, *SPATIAL), generator=generator, dtype=dtype)
    T = 0.5 + torch.rand((1, 1, *SPATIAL), generator=generator, dtype=dtype)
    return rho, u, T


def _equilibria(
    kinetics: Kinetics, rho: Tensor, u: Tensor, T: Tensor
) -> dict[str, Tensor]:
    """The equilibrium populations of the state ``(rho, u, T)``, by label."""
    return kinetics.equilibrium_populations(
        {"density": rho, "velocity": u, "temperature": T}
    )


def _noisy(kinetics: Kinetics, pops: dict[str, Tensor]) -> dict[str, Tensor]:
    """
    *pops* with a first-Hermite (momentum) and a multiplicative (energy) part added:

    observables that differ from the ones they were made at.
    """
    nodes = kinetics.lattice_for(GradPopulationContract.F).velocities
    f, g = pops["ft"], pops["gt"]
    c0 = nodes[:, 0].reshape(1, -1, *(1,) * (f.ndim - 2))
    return {"ft": f * (1.0 + 0.1 * c0), "gt": 1.1 * g}


def _reframed(
    frames: FixedFrameMap,
    pops: dict[str, Tensor],
    u: Tensor,
    T: Tensor,
    *,
    shift: ForceShift | None = None,
) -> Fields:
    """*pops*, which are in the frame ``(u, T)``, reframed into the frame of the
    observables they carry."""
    fields = Fields.ephemeral(
        dists=dict(pops), observables={"velocity": u.clone(), "temperature": T.clone()}
    )
    frames.reframe(
        fields,
        old_velocity=u,
        old_temperature=T,
        shift=shift,
    )
    return fields


# --------------------------------------------------------------------------- #
# The map
# --------------------------------------------------------------------------- #


def test_the_map_keeps_a_non_equilibrium_population_as_it_is() -> None:
    """A run in the fixed gauge never moves its populations."""
    kinetics = _kinetics()
    frames = _frames(kinetics)
    rho, u, T = _observables(kinetics)
    pops = _equilibria(kinetics, rho, u, T)["ft"].clone()
    pops[:, 0] *= 1.5
    frame = kinetics.frame_of(u, T)

    out = frames.transform_populations(
        pops, frame, frame, grad_contract=GradPopulationContract.F
    )

    assert out is pops


def test_a_population_is_rebuilt_from_its_raw_moments_in_the_lattice_frame() -> None:
    """What a ghost cell is made of: the raw moments of the populations in the lattice's
    own frame are the ones a boundary condition acts on, and the populations that have
    them are the cell's."""
    kinetics = _kinetics()
    frames = _frames(kinetics)
    rho, u, T = _observables(kinetics)
    pops = _equilibria(kinetics, rho, u, T)["ft"]
    frame = kinetics.frame_of(u, T)

    moments = frames.raw_population_moments(
        pops, frame, grad_contract=GradPopulationContract.F
    )
    rebuilt = frames.populations_from_moments(
        moments, frame, pops, grad_contract=GradPopulationContract.F
    )

    torch.testing.assert_close(rebuilt, pops, rtol=0.0, atol=1e-12)


def test_a_stencil_moves_the_populations_themselves() -> None:
    kinetics = _kinetics()
    frames = _frames(kinetics)
    rho, u, T = _observables(kinetics)
    pops = _noisy(kinetics, _equilibria(kinetics, rho, u, T))["ft"]
    frame = kinetics.frame_of(u, T)

    entries = frames.stencil_entries(
        pops, frame, dim=2, grad_contract=GradPopulationContract.F
    )

    assert set(entries) == {(node,) for node in range(pops.shape[1])}
    assert all(
        torch.equal(entries[(node,)], pops[:, node]) for node in range(pops.shape[1])
    )


# --------------------------------------------------------------------------- #
# The cell reframe
# --------------------------------------------------------------------------- #


def test_the_reframe_of_an_equilibrium_whose_observables_did_not_change_is_the_identity() -> (
    None
):
    """Populations at the equilibrium of their own state recover that state's
    observables, so the reframe moves neither the populations nor the observables."""
    kinetics = _kinetics()
    frames = _frames(kinetics)
    rho, u, T = _observables(kinetics)
    pops = _equilibria(kinetics, rho, u, T)

    out = _reframed(frames, pops, u, T)

    for label in LABELS:
        torch.testing.assert_close(out.dists[label], pops[label], rtol=0.0, atol=1e-12)
    for name, expected in (("density", rho), ("velocity", u), ("temperature", T)):
        torch.testing.assert_close(
            out.observables[name], expected, rtol=0.0, atol=1e-12
        )


def test_the_reframe_leaves_the_observables_it_recovered_as_the_populations_conserved_moments() -> (
    None
):
    """Populations with a momentum and an energy their state does not declare: the
    populations are not moved, and the observables are the moments they conserve."""
    kinetics = _kinetics()
    frames = _frames(kinetics)
    rho, u, T = _observables(kinetics)
    pops = _noisy(kinetics, _equilibria(kinetics, rho, u, T))
    probe = kinetics.observable_probe(pops, velocity=u, temperature=T)
    assert not torch.allclose(probe.observables["velocity"], u, atol=1e-3)

    out = _reframed(frames, pops, u, T)

    for name in ("density", "velocity", "temperature"):
        torch.testing.assert_close(
            out.observables[name], probe.observables[name], rtol=0.0, atol=1e-12
        )
    for label in LABELS:
        assert torch.equal(out.dists[label], pops[label])


def test_the_reframe_adds_the_staged_force_shift_to_the_observables_it_recovers() -> (
    None
):
    """The populations are short of the force's half step: the velocity the reframe
    leaves is the unshifted one plus ``delta``."""
    kinetics = _kinetics()
    frames = _frames(kinetics)
    rho, u, T = _observables(kinetics)
    pops = _noisy(kinetics, _equilibria(kinetics, rho, u, T))
    delta = 0.01 * torch.ones_like(u)

    plain = _reframed(frames, pops, u, T)
    shifted = _reframed(frames, pops, u, T, shift=ForceShift(velocity=delta))

    torch.testing.assert_close(
        shifted.observables["velocity"],
        plain.observables["velocity"] + delta,
        rtol=0.0,
        atol=1e-12,
    )
    for label in LABELS:
        assert torch.equal(shifted.dists[label], pops[label])


def test_the_velocity_channels_with_no_spatial_axis_are_zero_after_the_reframe() -> (
    None
):
    kinetics = _kinetics()
    frames = _frames(kinetics, pinned=(1,))
    rho, u, T = _observables(kinetics)
    assert float(u[:, 1].abs().max()) > 0.0
    pops = _equilibria(kinetics, rho, u, T)

    out = _reframed(frames, pops, u, T)

    assert torch.equal(out.observables["velocity"][:, 1], torch.zeros_like(u[:, 1]))
    torch.testing.assert_close(
        out.observables["velocity"][:, 0], u[:, 0], rtol=0.0, atol=1e-12
    )
    for label in LABELS:
        assert torch.equal(out.dists[label], pops[label])


def test_a_1d_mesh_pins_the_channels_the_frame_map_was_given() -> None:
    frames = _frames(pinned=(1,))
    u = torch.ones(1, 2, 8, dtype=frames.numeric.dtype)

    pinned = frames.pin_unused_velocity(u)

    assert frames.pinned_velocity_components == (1,)
    assert torch.equal(pinned[:, 1], torch.zeros_like(pinned[:, 1]))
    assert torch.equal(pinned[:, 0], u[:, 0])
