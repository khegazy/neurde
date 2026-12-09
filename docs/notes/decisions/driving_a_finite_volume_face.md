---
kind: decision
area: finite_volume
status: decided
opened: 2026-09-24
---

# Driving a finite-volume domain face

**Status:** decided, by decision and not by oversight, not to drive a finite-volume face
yet. `boundary.<axis>.<side>.<param>`
works on the Lattice Boltzmann path and refuses with a message on the
finite-volume one.

## Why the two differ

An LBM domain condition is an object (`BaseBoundary`) that prescribes named
macroscopic quantities each step, so a drive is an override it consults:
`set_driven` records `(axis, side) -> param -> value` and `Inlet` prefers it over
the run's parameters. Nothing else had to change.

A finite-volume run holds its faces as `BoundaryState`, which is frozen and
documented as _configuration the step reads and never writes_
(`neurde/solver/finite_volume/boundaries/state.py`). Driving a face means the step writes it,
which is the opposite of what that type says it is.

## The part that is a decision, not a mechanism

`neurde/solver/finite_volume/boundaries/ghost_states.py` has four dict-BC kinds --
`fixed_state`, `fixed_strip`, `split`, `moving_mach_shock` -- with different
payloads. `boundary.x.low.velocity.x` names a quantity, not a payload field, and
which field it lands in is per kind:

| kind                | plausible target                              |
| ------------------- | --------------------------------------------- |
| `fixed_state`       | the velocity component of `state`             |
| `fixed_strip`       | the same, inside `coord_min`/`coord_max` only |
| `split`             | ambiguous: which side of `threshold`?         |
| `moving_mach_shock` | already a function of time; a drive competes  |

The last two are the reason this is not a mechanical port. `split` has two
states and the binding names neither; `moving_mach_shock` computes its own
time-dependent state, so a driven velocity would either be ignored or silently
override the shock relation.

## What would settle it

Decide, per BC kind, whether a driven quantity is meaningful and which payload
field it reaches -- probably: yes for `fixed_state`, yes for `fixed_strip`, an
explicit error for `split` until the binding can name a side, and an explicit
error for `moving_mach_shock` because the two drives conflict.

Then either give the solver a driven-override layer that `ghost_state`
(`neurde/solver/finite_volume/boundaries/ghost_states.py`) consults, mirroring `BaseBoundary._driven`, or make `BoundaryState` mutable and
accept that it becomes state. The first keeps the type honest and is preferred.

Until then the refusal in `apply_boundary_faces`
(`neurde/runtime/control/consumers.py`, its `KeyError`) names this
page, so a case that binds a finite-volume face fails at the first accepted step
rather than animating nothing.

No test exercises that refusal: nothing under `tests/` calls
`apply_boundary_faces`, so the message and the failure point are unpinned.
