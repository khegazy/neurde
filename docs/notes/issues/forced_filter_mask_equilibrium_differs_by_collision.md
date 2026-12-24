---
kind: issue
area: lbm
status: open
opened: 2026-12-23
---

# Under a force, a collision filter judges the departure against a different equilibrium in each collision

**Status:** open (2026-12-23). The fix is not decided. It is a design choice about what a filter
sees, and the obvious fix changes forced KBC results away from main.

## Summary

The same filter config can keep different cells in a forced KBC, MRT or Corbetta run than in a
forced entropic run. The entropic collisions evaluate the filter against `state_equilibrium`. KBC,
MRT and Corbetta evaluate it against the carrier's `Feq`, which includes half the force. This
matters only when a force is applied and the filter reads the departure from equilibrium, such as
`{type: threshold, variable: F, calculator: {type: neq, variations: [L2]}}`. A filter on density
or `time_scale`, and any unforced run, are unaffected.

## The two equilibria of a forced step

1. **`Feq`, the carrier's equilibrium.** Under a body force, the solver builds it from velocities
   shifted by half the force. That shift is how the force enters the collision, and `Feq` is what
   the populations relax toward.
2. **`state_equilibrium`.** The collide step builds it from the populations' own, unshifted
   moments and passes it into `forward`.

So `F - Feq` carries part of the force as well as the true departure. A measurement of the
departure (the entropic scale, a learned scale) would count that part as nonequilibrium. For this
reason it runs inside `BaseCollision.measuring(fields, state_equilibrium)`, which puts
`state_equilibrium` in place of `Feq` for the length of the bracket.

## What each collision does now

| Collision                                 | Where the mask is computed                                                                | Equilibrium the filter sees |
| ----------------------------------------- | ----------------------------------------------------------------------------------------- | --------------------------- |
| Entropic: Newton, piecewise, limiter, MLP | `entropic_scale`, inside `measuring(fields, state_equilibrium)` (`EntropicBGK.forward`)   | `state_equilibrium`         |
| KBC (closed form and MLP)                 | `entropic_scale`, inside `measuring(fields)`, without `state_equilibrium` (`KBC.forward`) | `Feq`                       |
| MRT                                       | `acting_cells`, before any bracket (`MRT.forward`)                                        | `Feq`                       |
| Corbetta                                  | `acting_cells`. `forward` discards `state_equilibrium`                                    | `Feq`                       |

KBC's own split into shear and higher-order parts already uses `state_equilibrium` (its
`reference`). Only the scale's realization, and so its filter, runs without it.

## What main does

Main had no general filter. Only the learned MLP stabilizer held one (`filter_config` on
`MLPStabilizerConfig`), evaluated in `BaseStabilizer.forward` after it swapped `Feq` for the
`state_equilibrium` it was given.

- Main's entropic collision passed `state_equilibrium` to its stabilizer (`entropic.py`,
  `self.stabilizer(fields, state_equilibrium=state_equilibrium)`). The branch matches.
- Main's KBC called `self.stabilizer(fields)` without it (`kbc.py`). A KBC with a learned MLP
  stabilizer and a `filter_config` therefore evaluated its filter, and its scale, against `Feq`.
  The branch matches this too.
- MRT and Corbetta had no filter on main.

The branch reproduces main here. The inconsistency was already in main, for KBC.

## The fix to decide

**Proposal (not decided):** compute the mask against `state_equilibrium` in every collision, so
that a filter judges the true departure whatever the collision. This is about one line in each of
`KBC.forward` (pass `state_equilibrium` to `measuring`), `MRT.forward` (call `acting_cells` inside
`measuring(fields, state_equilibrium)`) and Corbetta's `forward` (the same). Add a test of a forced
run with a filter on `|F - Feq|`, which checks that every collision keeps the same cells.

**What it costs.**

- For KBC, passing `state_equilibrium` to `measuring` also changes the learned KBC scale under a
  force, not only its filter. Forced KBC runs would then differ from main. The collisions are
  meant to match main bit for bit, with two stated exceptions: the relax arithmetic of decision 50,
  and solid cells. A third exception would have to be accepted, or the change limited to the mask.
- Limiting the change to the mask means computing the filter inside the bracket and the scale
  outside it. That is more code than the one line.

**Leave it as is** if no forced case uses a filter that reads `Feq`, and record the rule on
`BaseCollision.filter`. Then a filter compares against `Feq` in KBC, MRT and Corbetta, and against
`state_equilibrium` in the entropic collisions.

## Found by

The adversarial review of the collision-filter work (2026-12-23), finding 4. It was confirmed by
reading the code of the branch and of main. No forced run was compared.
