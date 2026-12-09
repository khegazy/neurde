---
kind: plan
area: acoustic
status: proposed
opened: 2026-11-03
---

# Acoustic and weakly compressible as one physics

**Status:** open idea, nothing built. Read from the code at `8d03449ed` (2026-11-03), and checked
by running both physics' LBM minimal cases through the same conformance cells
(`tests/support/conformance_cells.py`, 4 steps each). No pulse was run on both, so "the same
physics" below is from the declarations, not from a comparison of dispersion or attenuation.

## What is already the same

Both are `SingleRelaxationBGK` over one isothermal population:

- one population `F` (`Role.MASS`), density `ΣF`, momentum `ΣF c`, the same `Moment` declarations;
- the lattice temperature pinned, `tau = 1/2 + nu_l / theta_0`, a driven `kinematic_viscosity`;
- the pressure is a fluctuation about a rest value, `c²(ρ − ρ₀)`
  (`PressureConvention.FLUCTUATION`, an authored `p_ref` for the ambient level);
- the same temperature unit, `C_u²` (`lattice_variance`);
- the Guo body force and the multipole sources (`GuoBodyForceTarget`, `MultipoleSourceTarget`),
  with the same Eq. 17 and 18 half step of the density and momentum;
- the same closures: acoustic cases author `entropic` (14), `polynomial` (6) and
  `levermore_isothermal` (1), weakly compressible ones `entropic` and `polynomial`. Neither is a
  linear equilibrium, so "linearised" describes the regime acoustic is used in
  (`rollout_checks` warns when the flow is not small against the sound speed), not a different
  collision;
- the learned `F` closure (`models/learned_closure_mlp_f.yaml`, inputs `density`, `velocity`, trained on an
  acoustic case) names no physics.

## What differs

|                         | acoustic                                                                                                                                                                                                                                                                                                                                                                                   | weakly compressible                                                                                                                                 |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| **medium**              | layers, smooth gradients, interfaces (also inclined), media from files: a sound speed and density per cell, carried as link length (`n = c / c_s`, fractional streaming), populations crossing an interface scattered by an impedance rule. `neurde/physics/acoustic/{medium,interface,transfer,field}.py`, about 900 lines, plus the medium half of `parameters.py` and `StreamCorrection` | none; one rest density and the lattice sound speed                                                                                                  |
| **viscosity input**     | `kinematic_viscosity` (required), per layer if a medium                                                                                                                                                                                                                                                                                                                                    | `reynolds` and `mach`, `nu_l = U L / Re`; also `molar_mass`, `fluid`, `gas_temperature`                                                             |
| **sound speed**         | the lattice's, per layer through the link length; no Mach number                                                                                                                                                                                                                                                                                                                           | the lattice's, with the `gamma R T = c_s²` consistency guard of `IsothermalPhysics`                                                                 |
| **grid optimizer**      | points per wavelength and an acoustic Courant anchor (`acoustic/optimize_grid.py`)                                                                                                                                                                                                                                                                                                         | Reynolds number, Mach match, acoustic or diffusive scaling (`weakly_compressible_isothermal_fluids/optimize_grid.py`)                               |
| **capabilities**        | `StreamCorrection`                                                                                                                                                                                                                                                                                                                                                                         | `GasConstant`, `StatedByPressure`, `ShiftedPopulations`; the class flags `subgrid_eddy_viscosity` and `preserves_geometry`                          |
| **records**             | adds `momentum`, and `interface_position` as a quantity                                                                                                                                                                                                                                                                                                                                    | none of those                                                                                                                                       |
| **faces and obstacles** | with a medium of `n != 1`, no Riemann outflow, no obstacle, no face that reads the velocity, no decomposition (`require_domain`)                                                                                                                                                                                                                                                           | as the LBM takes them                                                                                                                               |

## What the LBM matrix says about the gap

Run on the same cells (`weakly_compressible` and `acoustic` columns of the probe, LBM only), the
outcomes differ in four places, and only three are the physics:

1. **Inlet** (4 cells): acoustic is accepted and fails at the first step, "an inlet prescribes the
   freestream speed, which the parameters of Acoustic do not state". Weakly compressible has a
   Mach number. This is the missing `reference.velocity`, already a known late cell
   ([the LBM conformance matrix](../research/lbm_conformance_matrix.md)).
2. **Turbulence models** (4 cells): refused on acoustic by the missing `subgrid_eddy_viscosity`
   flag, step on weakly compressible.
3. **Body-force laws** (`constant`, `linear`, `random_modes`): refused on acoustic by the LBM forcing gate, which is an
   `isinstance` chain over physics classes (`build_forcing_term` in `neurde/solver/lbm/forcing/build.py`), not
   by anything in the physics.
4. **Collisions and stability models** (about 10 cells): artefacts of the shipped case. Acoustic's
   minimal case authors a multipole source, which supports BGK and entropic BGK only, and ships
   `stability: none`; weakly compressible's authors neither.

Walls (11/19 each) and continuum IBM (6/11 each) step identically. So away from the medium the
two physics are one physics under three different spellings of a flag.

## Why a merge looks possible, and what it would not remove

- Acoustic with no medium is weakly compressible with `nu` authored instead of `Re` and `Ma`. The
  medium is what has no counterpart on the other side, and it is optional by construction
  (`self.medium is None` for a uniform case, every medium hook returns early).
- A physics with an optional `medium` block would take the capabilities acoustic lacks
  (state faces, subgrid closures, shifted populations), and the
  refusals acoustic states for a medium (`require_domain`) would become conditions on the block
  being present, as they already are.
- It would not remove: the two grid optimizers (a wavelength and a Reynolds number derive
  different things; the choice would follow which inputs the case authors), the medium's own
  refusals, or the medium-specific tests (18 files under `tests/physics/acoustic/`).
- On the finite-volume solver it removes one blocker. A `finite_volume` model reads `get_pressure` (`BasePhysics.get_pressure` raises
  `... has no get_pressure relation` for a physics that states none), and `Acoustic` states it. What would still fail there is what
  weakly compressible already fails on the finite-volume solver: `multipole_sources` (the finite-volume solver's source path takes energy
  and momentum only, not a mass source), the absorbing sponge (refused on every finite-volume face), and a
  medium (refused for the `finite_volume` kind, by the same `validate_for_populations` hook shallow water
  uses).

## Size of the change, by reading

References to the two names, in files:

|                     | `neurde/` | `tests/` | `simulations/` | `configs/` | `docs/` |
| ------------------- | -------- | -------- | -------------- | ---------- | ------- |
| acoustic            | 48       | 101      | 37             | 6          | 59      |
| weakly compressible | 13       | 42       | 30             | 1          | 24      |

Most of the 48 are the `neurde/physics/acoustic/` package itself. Outside it the generic code that
names the physics is small: the `PhysicsConfig` union (`neurde/config/components/physics.py`), the
registry import (`neurde/physics/plugins.py`), the athermal-physics names
(`_ATHERMAL_PHYSICS_NAMES` in `neurde/units/validation.py`), and the registered grid optimizer. The 23 cases that name
`physics: acoustic` (21 under `simulations/acoustic/`, 2 testing fixtures) change. By the repository's rule there is no alias: cases, docs and tests change in
the same commit, and the identity keys of the acoustic cases move (the physics type is part of the
hash; no PR note needed for that).

## Open questions

1. **Which name survives, and where the medium lives.** `acoustic` names the use, `weakly
compressible` the physics; neither names a physics that has a medium. A third name, or the
   medium as a block of the physics that exists, is the first decision.
2. **The viscosity input.** The merged parameters take `kinematic_viscosity` or `reynolds` with
   `mach`. That is the rule [viscosity_input_unification.md](viscosity_input_unification.md)
   already proposes for every physics, so the merge should follow it, not decide it again.
3. **A sound speed per layer replaces a Mach number.** What `mach` and the freestream mean for a
   layered case (an inlet needs a speed) needs stating; acoustic's inlet fails for exactly this.
4. **Whether acoustic's equilibrium should be linear.** Its cases use the nonlinear `entropic`
   and `polynomial` closures. Whether the Xia et al. and Xiao et al. physics use a linear
   equilibrium was not checked; if they do, the merged physics has a closure to add, not only
   parameters to fold.
5. **The unit systems.** Both physics' sound speed is `sqrt(θ₀) C_u` in the case's units; whether a physical-unit
   acoustic run (`units: SI`, `p_ref`) and a weakly compressible one with `gas_temperature`
   resolve their pressure offset the same way was not compared.

## Steps that need no decision, in the order they pay

1. Give acoustic what it is missing without moving anything: `reference.velocity` for an inlet,
   the `subgrid_eddy_viscosity` flag. These shrink the table above to the medium and the inputs,
   and each is checked by moving its matrix cell.
2. Move the LBM forcing gate from an `isinstance` chain to a declared capability, so a physics
   that carries `GuoBodyForceTarget` is not refused by name.
3. Add medium cells to the matrix (a layered case against each face, wall, IBM mode and forcing
   law), because after the merge every refusal of the medium is conditional and today they are
   unconditional on the acoustic physics.
4. Then the merge itself.

## Not verified

The "same physics" claim is from the declarations. No wave was run on both; dispersion,
attenuation and the effect of the closure on a pulse were not compared. The line counts and file
counts are `wc` and `git grep -l` over the tree, upper bounds for the work. The inlet, turbulence
and forcing differences are from 4-step cells on a 40 x 40 grid. The finite-volume spike did not step a
source case.
