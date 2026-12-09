---
kind: plan
area: closures
status: deferred
opened: 2026-11-11
---

# The warm-start regions belong to the maximum-entropy closures

**Status:** deferred, nothing built. The state that carries a maximum-entropy solve from one
step to the next lives on every equilibrium, and only two of them use it.

## What is there

`BaseEquilibrium` (`neurde/equilibrium_closures/base_equilibrium.py`, 623 lines) holds the warm-start
regions: `_warm_starts`, `warm_start`, `resolve_warm_start`, `set_warm_start`,
`seed_warm_start`, `solve_on_cells`, `solve_learning_only_inside`, and the checkpoint,
localize and reset of them, about 100 lines. A region is a named set of Lagrange multipliers
(the bulk, an inlet face, an obstacle wall, a thermal ghost).

- Only `MaxentEquilibrium` (`levermore`, `levermore_isothermal`) reads a region
  (`resolve_warm_start` in its `equilibrium`). `equilibrium_on_observables` hands `warm_start=` to
  every closure, and each of the others swallows it in `**kwargs`.
- `at_cells(..., region=, seed=)` is how a caller names a region. Thirteen call sites in ten
  files do: the lattice's boundary operations, the inlet, the convective, characteristic,
  Riemann and pressure outlets, the ghost walls and the obstacle manager, the continuum-IBM
  manager and the fixed region, and `TrialSolver.equilibrium_at_cells`. They pass it to
  whichever closure the case configures, so a closure that keeps no multipliers has to accept it.
- A closure that is not a maximum-entropy one has empty regions: its `checkpoint_state` is
  `None` and its `localize_state` does nothing.
- `seed_warm_start` has no production caller
  ([`test_only_definitions_held_back.md`](../issues/test_only_definitions_held_back.md)).

## Design

`MaxentEquilibrium` owns the regions and their state. `BaseEquilibrium.at_cells` keeps its
signature and delegates the solve of the cells to one hook (`solve_cells(solve, cells, region,
seed)`) whose default solves them cold; `MaxentEquilibrium` overrides it with
`solve_on_cells` / `solve_learning_only_inside`. The memo of an equilibrium fixed by
prescribed observables (`_fixed`) stays on the base, since it serves every cell-local closure.
The callers do not change.

## Order

1. The hook and the move, with `tests/equilibrium_closures/test_cell_subsets.py` unchanged as the
   check (it asks each way of solving a set of cells of a maximum-entropy closure).
2. The decision on `seed_warm_start`: wired to the initial condition (an initial state that
   hands the equilibrium its multipliers), or removed.

## Behaviour changes

None intended. The checkpoint payload of a closure that is not a maximum-entropy one stays
`None`.

## Not verified

That `at_cells` of a closure that is not a maximum-entropy one never depends on a region
(the learned closures take the `windowed` path and the cell-local ones `solve(observables, None)`),
and what the thirteen call sites assume of a region they name for such a closure.
