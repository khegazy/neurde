---
kind: issue
area: data
status: open
opened: 2026-11-25
---

# The identity key does not cover the code of an initializer

**Status:** open. Found when `wake_kick_cells` of `simulations/flow_around_objects/initialize.py` was made symmetric. The initial state of `cylinder_acoustic` changed, and `scripts/identity_keys.py diff` showed no moved key.

## What the key covers

`Identity` (`neurde/context/identity.py`) holds one digest for each concern: physics, numerics, generator, representation and control. The physics digest covers the lattice, the collision, the closure, the boundaries and the initial conditions **of the config**. The key is the simulation directory name, `<group>/<case id>/<identity key>`.

An initializer is code: `simulations/<group>/initialize.py`, or the library's own initial states in `neurde/initialization/`. The key reads the config that the initializer receives. It does not read the initializer.

## The problem

A change to an initializer changes the initial state, and so every run of the case. The key stays the same. A dataset that exists under the old key stays there, and a new run with the same config finds it complete and does not run again (grids skip a complete simulation directory). A training run then reads data of the old initial state, and nothing says so.

The same holds for any code that decides what a run writes and that no config key names: an initializer, a physics source term, a boundary condition. The solver code is outside the key too. The key therefore says "the same config", not "the same data".

## What to decide

- Whether the key should say "the same data" or "the same config". The second is the contract today, and it keeps a dataset findable after a refactor that changes no number.
- If the first: what carries the version. Options:
  - A version string on each initializer, set by its author (`@initializer(version=2)`), digested into the physics concern. The author must bump it, and nothing checks that.
  - A hash of the source of the initializer function. It moves on a comment or a rename, and it does not cover what the initializer calls.
  - A record in the dataset (`config.yaml` beside `rollout.h5`) of the commit of the code that wrote it, and a warning on a read when the code differs. The key does not move, and a stale dataset is named.
- What the identity-key script (`scripts/identity_keys.py`) should report for an initializer change.

## Evidence

- `wake_kick_cells` in `simulations/flow_around_objects/initialize.py`: the y slice changed from cells 115 to 124 to cells 115 to 125. `scripts/identity_keys.py diff` reported "no identity moved".
- `docs/config/index.qmd` ("Where things are") and CLAUDE.md state what the key digests. Neither says that code is outside it.
