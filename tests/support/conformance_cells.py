# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The cells of the LBM conformance matrix: every physics crossed with every physics component.

A *cell* takes one physics' minimal case and swaps in ONE component: a closure, a collision,
a stabilizer, a shock viscosity, an eddy closure, a domain face, an obstacle wall,
an immersed-boundary mode or a forcing law. `tests.support.conformance.observe` says what it
does; the standard and the baseline are in `docs/notes/research/lbm_conformance_matrix.md`.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import yaml
from neurde.config.project import Project
from tests.support.solvers import flow_literal

type Overrides = tuple[str, ...]

ROLLOUT_STEPS = 3
BOUNDARY_STEPS = 60
"""A pulse 16 cells from a face reaches it in about 30 steps."""

GRID = "++case.discretization.spatial.grid=[40,40]"


@dataclass(frozen=True, slots=True)
class MatrixPhysics:
    """A physics' minimal case and the labels of its populations."""

    case: str
    labels: tuple[str, ...]


PHYSICS: dict[str, MatrixPhysics] = {
    "compressible_fluids": MatrixPhysics("testing/minimal_compressible", ("F", "G")),
    "weakly_compressible": MatrixPhysics("testing/minimal_weakly", ("F",)),
    "acoustic": MatrixPhysics("testing/minimal", ("F",)),
    "mhd": MatrixPhysics("testing/minimal_mhd", ("F", "Gmag")),
    "shallow_water": MatrixPhysics("testing/minimal_swe", ("F",)),
}

CLOSURES = (
    "entropic",
    "extended",
    "levermore",
    "levermore_isothermal",
    "polynomial",
    "mhd_f",
    "mhd_g",
)
COLLISIONS = (
    "bgk",
    "entropic_bgk",
    "kbc",
    "kbc_central",
    "mrt",
    "hrr",
    "recursive_regularized",
    "regularized",
)
STABILIZERS = (
    "none",
    "entropic",
    "entropy_limiter",
    "piecewise",
    "kbc",
)
SHOCK = ("ducros_sensor", "pressure_sensor")
EDDY = ("smagorinsky", "wale", "vreman", "sigma", "dynamic_gradient_smagorinsky")


@dataclass(frozen=True, slots=True)
class Variant:
    """One way to state a cell, and the same run without the component."""

    overrides: Overrides
    control: Overrides | None = None


@dataclass(frozen=True, slots=True)
class Cell:
    """A component in a physics; the first of its *variants* that runs stands for it (a
    face is tried with each partner on the other side of the axis)."""

    physics: str
    axis: str
    name: str
    variants: tuple[Variant, ...]
    steps: int = ROLLOUT_STEPS

    @property
    def id(self) -> str:
        return f"{self.physics}/{self.axis}/{self.name}"


def _set(path: str, value: object) -> str:
    return f"++case.{path}={flow_literal(value)}"


def stabilizer(name: str) -> Overrides:
    """The collision's stabilizer set to the preset *name* of
    ``configs/collision/stabilizer``, or to none for ``"none"``, whether the case ships
    one or not (a preset cannot be swapped into a case that has none)."""
    if name == "none":
        return (_set("collision.stabilizer", None),)
    block = yaml.safe_load(
        (
            Project.current().configs / "collision/stabilizer" / f"{name}.yaml"
        ).read_text()
    )
    return (_set("collision.stabilizer", None), _set("collision.stabilizer", block))


def _faces(low: dict[str, object], high: dict[str, object]) -> Overrides:
    """The x axis open with these faces; y stays periodic."""
    return (
        _set("boundary_conditions.Periodic.axes", ["y"]),
        _set("boundary_conditions.x", {"low": low, "high": high}),
    )


def _link_wall(**wall: object) -> Overrides:
    obstacle = {
        "kind": "Cylinder",
        "enforcement": "link_wall",
        "center": [20, 20],
        "radius": 5,
        "wall": wall,
    }
    return (_set("obstacles", [obstacle]),)


def _ibm(**options: object) -> Overrides:
    obstacle = {
        "kind": "Cylinder",
        "enforcement": "continuum_ibm",
        "center": [20, 20],
        "radius": 5,
        "ibm": options,
    }
    return (_set("obstacles", [obstacle]),)


def _rigid_wall(**wall: object) -> Overrides:
    obstacle: dict[str, object] = {
        "kind": "RigidWall",
        "enforcement": "link_wall",
        "axis": 1,
        "position": 20,
        "start": 8,
        "end": 30,
    }
    if wall:
        obstacle["wall"] = wall
    return (_set("obstacles", [obstacle]),)


def _cell(
    physics: str,
    axis: str,
    name: str,
    overrides: Overrides,
    control: Overrides | None = None,
    *,
    steps: int = ROLLOUT_STEPS,
) -> Cell:
    return Cell(physics, axis, name, (Variant(overrides, control),), steps)


def _closure_cells(physics: str) -> Iterator[Cell]:
    """
    Each closure on each population.

    A closure named alone replaces the block the case
    authors, so a closure on shallow water has no ``physics_type``, which only the
    polynomial equilibrium reads. The ``[swe]`` cell states it.
    """
    shallow = physics == "shallow_water"
    for label in PHYSICS[physics].labels:
        for name in CLOSURES:
            swap = f"++case.equilibrium_closure.{label}={name}"
            if shallow and label == "F" and name == "polynomial":
                swe = f"++case.equilibrium_closure.{label}={{type: {name}, physics_type: swe}}"
                yield _cell(physics, "equilibrium", f"{label}={name} [swe]", (swe,))
            yield _cell(physics, "equilibrium", f"{label}={name}", (swap,))


def _boundary_cells(physics: str) -> Iterator[Cell]:
    """Each face on the high side of x, and an inlet on the low side, against two
    partners: the zero-gradient face, which every physics but shallow water takes, and
    the convective one. A face acts like the zero-gradient face (its control) only
    where it does nothing."""
    neuman: dict[str, object] = {"type": "neuman"}
    convective: dict[str, object] = {"type": "convective_outflow"}
    partners = (neuman, convective)
    open_faces: dict[str, dict[str, object]] = {
        "characteristic_outflow": {"type": "characteristic_outflow"},
        "riemann_outflow": {"type": "riemann_outflow", "velocity": 0.0},
        "pressure_outlet": {"type": "pressure_outlet"},
        "robin": {"type": "robin", "wall_flux": 0.0},
        "wall": {"type": "wall"},
    }
    for name, face in {"neuman": neuman, "convective_outflow": convective}.items():
        yield Cell(
            physics,
            "boundary",
            f"high={name}",
            tuple(Variant(_faces(partner, face)) for partner in partners),
            BOUNDARY_STEPS,
        )
    for name, face in open_faces.items():
        yield Cell(
            physics,
            "boundary",
            f"high={name}",
            tuple(
                Variant(_faces(partner, face), _faces(partner, neuman))
                for partner in partners
            ),
            BOUNDARY_STEPS,
        )
    for name, face in {
        "convective_outflow": convective,
        "pressure_outlet": open_faces["pressure_outlet"],
    }.items():
        sponged = {**face, "absorbing": {"width": 6, "sigma_max": 0.1}}
        yield Cell(
            physics,
            "boundary",
            f"high={name}+sponge",
            tuple(
                Variant(_faces(partner, sponged), _faces(partner, face))
                for partner in partners
            ),
            BOUNDARY_STEPS,
        )
    inlet: dict[str, object] = {"type": "inlet"}
    yield Cell(
        physics,
        "boundary",
        "low=inlet",
        tuple(Variant(_faces(inlet, p), _faces(neuman, p)) for p in partners),
        BOUNDARY_STEPS,
    )
    free_inlet: dict[str, object] = {"type": "inlet", "mass": "free"}
    yield Cell(
        physics,
        "boundary",
        "low=inlet mass=free",
        tuple(Variant(_faces(free_inlet, p), _faces(neuman, p)) for p in partners),
        BOUNDARY_STEPS,
    )
    sponge: dict[str, object] = {
        "type": "neuman",
        "absorbing": {"width": 6, "sigma_max": 0.1},
    }
    yield Cell(
        physics,
        "boundary",
        "high=neuman+sponge",
        (Variant(_faces(neuman, sponge), _faces(neuman, neuman)),),
        BOUNDARY_STEPS,
    )


def _wall_cells(physics: str) -> Iterator[Cell]:
    plain = _link_wall(type="solid_wall")
    yield _cell(physics, "obstacle", "solid_wall", plain)
    for name, wall in {
        "free_slip": {"momentum": "free_slip"},
        "bouzidi": {"geometry": "bouzidi"},
        "interior=fixed_equilibrium": {"interior": "fixed_equilibrium"},
        "thermal=none": {"thermal": "none"},
        "thermal=isothermal": {"thermal": "isothermal"},
        "thermal=adiabatic": {"thermal": "adiabatic"},
        "thermal=robin": {
            "thermal": "robin",
            "reaction_rate": 0.1,
            "equilibrium_temperature": 0.2,
        },
        "ladd_correction": {"apply_ladd_correction": True},
        "magnetic=conducting": {"magnetic": "conducting"},
        "magnetic=insulating": {"magnetic": "insulating"},
    }.items():
        yield _cell(physics, "obstacle", name, _link_wall(type="solid_wall", **wall))
    # A wall hotter than the fluid (0.2) shows a thermal condition that acts.
    cold = _link_wall(type="solid_wall", thermal="none")
    yield _cell(
        physics,
        "obstacle",
        "thermal=robin, hotter than the fluid",
        _link_wall(
            type="solid_wall",
            thermal="robin",
            reaction_rate=0.5,
            equilibrium_temperature=0.3,
        ),
        cold,
    )
    yield _cell(
        physics,
        "obstacle",
        "type=link_bounce_back",
        _link_wall(type="link_bounce_back"),
    )
    yield _cell(
        physics,
        "obstacle",
        "type=fixed_equilibrium",
        _link_wall(type="fixed_equilibrium", density=1.0, velocity=0.0),
    )
    yield _cell(physics, "obstacle", "RigidWall", _rigid_wall())
    yield _cell(
        physics,
        "obstacle",
        "RigidWall link_bounce_back",
        _rigid_wall(type="link_bounce_back"),
    )
    region: dict[str, object] = {
        "kind": "FixedEquilibriumRegion",
        "enforcement": "link_wall",
        "center": [20, 20],
        "radius": 5,
        "density": 1.0,
        "velocity": 0.0,
    }
    yield _cell(
        physics, "obstacle", "FixedEquilibriumRegion", (_set("obstacles", [region]),)
    )


def _ibm_cells(physics: str) -> Iterator[Cell]:
    plain = _ibm()
    yield _cell(physics, "ibm", "default", plain)
    for name, options in {
        "interior=volume_forced": {"interior": "volume_forced"},
        "interior=blanked": {"interior": "blanked"},
        "thermal=t_passive": {"thermal": "t_passive"},
        "thermal=isothermal": {"thermal": "isothermal", "wall_temperature": 0.2},
        "thermal=hybrid_neumann": {"thermal": "hybrid_neumann"},
        "thermal=hybrid_dirichlet": {
            "thermal": "hybrid_dirichlet",
            "wall_temperature": 0.2,
        },
        "transfer=onesided": {"transfer": "onesided"},
        "transfer=onesided_mls": {"transfer": "onesided_mls"},
        "weight_calibration=reciprocal": {"weight_calibration": "reciprocal"},
    }.items():
        yield _cell(physics, "ibm", name, _ibm(**options), plain)


def _forcing_cells(physics: str) -> Iterator[Cell]:
    """Each forcing law against the case unforced (the acoustic case authors a
    source)."""
    unforced: Overrides = (
        ("~case.physics.forcing_term",) if physics == "acoustic" else ()
    )
    # The weakly compressible Guo force reads the polynomial equilibrium.
    polynomial: Overrides = (
        ("++case.equilibrium_closure.F=polynomial",)
        if physics == "weakly_compressible"
        else ()
    )
    laws: dict[str, dict[str, object]] = {
        "constant": {"type": "constant", "force": [1.0e-5, 0.0]},
        "linear": {"type": "linear", "rate": 4.6e-4, "solenoidal": True},
        "random_modes": {
            "type": "random_modes",
            "seed": 1,
            "correlation_time": 10.0,
            "variance": 1.0e-6,
            "maximum_mode": 2.0,
        },
        "uniform_energy": {"type": "uniform_energy", "rate": 1.0e-6},
        "multipole_sources": {
            "type": "multipole_sources",
            "sources": [
                {
                    "type": "monopole",
                    "position": [20, 20],
                    "amplitude": 0.0005,
                    "width": 3.0,
                }
            ],
        },
    }
    for name, law in laws.items():
        yield _cell(
            physics,
            "forcing",
            name,
            (*unforced, *polynomial, _set("physics.forcing_term", law)),
            (*unforced, *polynomial),
        )


def cells(physics: str) -> Iterator[Cell]:
    """Every cell of *physics*: the case as shipped, then one component swapped in."""
    yield _cell(physics, "case", "as shipped", ())
    yield from _closure_cells(physics)
    unstabilized = stabilizer("none")
    for name in COLLISIONS:
        # A collision that relaxes with the physics' time scale discards a stabilizer,
        # which a case that ships one is refused for.
        swap = (f"collision@case.collision={name}",)
        reads_no_scale = name not in ("entropic_bgk", "kbc", "kbc_central")
        yield _cell(physics, "collision", name, (*swap, *unstabilized * reads_no_scale))
    for name in STABILIZERS:
        # `none` is the case with no stabilizer, the control the others are held to.
        control = None if name == "none" else unstabilized
        yield _cell(physics, "stabilizer", name, stabilizer(name), control)
    for name in SHOCK:
        yield _cell(
            physics,
            "shock",
            name,
            (f"+subgrid/shock@case.subgrid.shock={name}",),
        )
    for name in EDDY:
        yield _cell(physics, "eddy", name, (f"+subgrid/eddy@case.subgrid.eddy={name}",))
    yield from _boundary_cells(physics)
    yield from _wall_cells(physics)
    yield from _ibm_cells(physics)
    yield from _forcing_cells(physics)


def all_cells() -> tuple[Cell, ...]:
    return tuple(cell for physics in PHYSICS for cell in cells(physics))
