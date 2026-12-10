---
kind: issue
area: units
status: open
opened: 2026-08-26
---

# Obstacle cases substitute `R_specific = 1` in the freestream closure

**Status:** open. Nothing shipped is affected: no checked-in obstacle case
(`flow_around_objects`, `engines`, `ibm`, `motion`) declares SI or CGS; the only
physical-unit cases under `simulations/` are the weakly compressible
`testing/minimal_weakly_optimal` and the three acoustic `xia-*` cases. The defect is reached the moment an obstacle
case declares a physical unit system and leaves the gas constant to be resolved
from a fluid or the default (air).

## The defect

The obstacle cases close the freestream through `apply_freestream_closure`
([`neurde/physics/base/freestream.py`](https://github.com/khegazy/neurde/blob/main/neurde/physics/base/freestream.py)):
the case hooks call it directly (for example
`parameters_calculator_cylinder_acoustic` in
[`flow_around_objects/initialize.py`](https://github.com/khegazy/neurde/blob/main/simulations/flow_around_objects/initialize.py)),
and `complete_parameters` runs it for every case that authors `mach`
through `inline_freestream`
([`neurde/physics/base/parameters.py`](https://github.com/khegazy/neurde/blob/main/neurde/physics/base/parameters.py)).
The closure computes the freestream speed from the ideal-gas sound speed
(`_closed_freestream` in `freestream.py`):

$$c = \sqrt{\gamma R_\mathrm{specific} T}, \qquad u_\infty = \mathrm{Ma}\,c$$

and, with `freestream_hold: reynolds`, the viscosity from `u_inf` and the length
(also `_closed_freestream`).
So a wrong `R_specific` reaches the solve: `reference.velocity` and the
Reynolds-derived viscosity (and therefore tau) both inherit it.

`R_specific` is the **authored** value, and it is `None` when the case names a
`fluid` or a `molar_mass`, or nothing. The closure substitutes 1.0 for `None`, in
two places:

- `apply_freestream_closure` in `freestream.py`
- `close_freestream` in `freestream.py` (the re-closure after a runtime drive)

  1.0 is the lattice convention, so the substitution is exact under
  `units: lattice` and `units: none`, and invisible there. Under SI, CGS or custom
  the run's gas constant is the resolved one (air: 287 J/(kg·K) in SI), and the
  speed is wrong by `sqrt(R)`; with a physical temperature it is dimensionally not
  a speed (`sqrt(K)`).

## What the right value is

The physics' resolved gas constant,
`CompressibleFluidsPhysicsParameters.resolved_gas_constant`
([`neurde/physics/compressible_fluids/parameters.py`](https://github.com/khegazy/neurde/blob/main/neurde/physics/compressible_fluids/parameters.py)),
with precedence `R_specific` > `molar_mass` > named `fluid` > air, resolved
against the unit system. The physics side already uses it correctly:
`default_convection_velocity` computes `sqrt(gamma * R_specific * T_ref)` from the
resolved parameters
([`neurde/physics/compressible_fluids/physics.py`](https://github.com/khegazy/neurde/blob/main/neurde/physics/compressible_fluids/physics.py)).

## Open decision

`resolved_gas_constant` needs the run's `UnitSystem` (the unit system and its SI factors).
`apply_freestream_closure(vars, *, hold)` and `close_freestream(ctx)` do not take
it, and only `close_freestream` has the context that holds it. The fix
is to hand the closure the resolved gas constant instead of letting it default to
1.0: either pass `units` through
`inline_freestream` and the hooks, or resolve once and pass `r_specific`. Which one
should be decided with the freestream callers (`inline_freestream`, the
`simulations/{flow_around_objects,ibm,motion}` hooks, `close_freestream`).

## Acceptance

- A compressible obstacle case under `units: SI` with `fluid: air` (or no gas
  constant) and `mach` authored gets `reference.velocity = Ma · sqrt(γ R_air T)`,
  and the Reynolds-derived viscosity follows from it.
- `close_freestream` after a driven `mach` or `reference.length` agrees with the
  initial closure.
- Under `units: lattice` the numbers are unchanged (R resolves to 1).
