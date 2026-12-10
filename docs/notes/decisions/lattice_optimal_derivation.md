---
kind: decision
area: units
status: decided
opened: 2026-09-04
---

# `units: lattice` cannot use the `optimal` discretization mode

**Status:** decided (September 2026): the combination is refused, not supported.
Not a regression: it never produced a lattice-frame run, it just failed silently
to be one.

## What happens

```
units: lattice
discretization:
  optimal: {...}
```

is refused by the preprocessing app (`python -m neurde.apps.optimize_grid`),
before any run exists:

> optimize_grid needs a physical unit system (SI, CGS or custom); under units:
> lattice every scale is 1 and there is no dx to derive.

The derivation is a preprocessing step
([`docs/campaigns/optimize-grid.qmd`](../../campaigns/optimize-grid.qmd)), and the
refusal is the `units.system == "lattice"` guard in the optimize-grid entry point in
[`neurde/runtime/optimize_grid.py`](https://github.com/khegazy/neurde/blob/main/neurde/runtime/optimize_grid.py).

## Why

`units: lattice` asserts every characteristic scale is exactly 1, which is what
makes "the numbers in the config are the numbers the solver computes with" true
(`Simulator._check_lattice_unit_system` in
[`neurde/simulation/simulator.py`](https://github.com/khegazy/neurde/blob/main/neurde/simulation/simulator.py)).

The `optimal` mode derives the grid from the physics instead. With no physical
characteristic length the planners fall back to `L0 = U0 = 1` and return
`dx_p = 1/N`, `dt_p = u_l/N` — for example the weakly compressible planner, where
`resolve_char_length` returns 1.0 for an unauthored `reference.length`
(`resolve_char_length` in [`neurde/units/optimal.py`](https://github.com/khegazy/neurde/blob/main/neurde/units/optimal.py))
and the reference velocity falls back to 1.0
(`WeaklyCompressibleGridOptimizer.optimize` in
[`neurde/physics/weakly_compressible_isothermal_fluids/optimize_grid.py`](https://github.com/khegazy/neurde/blob/main/neurde/physics/weakly_compressible_isothermal_fluids/optimize_grid.py)).
Those are not 1, so such a run is never at the fixed point.

## What it would take to support

Teach each physics' grid optimizer (`neurde/physics/<physics>/optimize_grid.py`) a lattice branch that pins
`dx = dt = 1` and solves for what is actually free in that frame: the grid count
`N` from the Reynolds/Mach/tau targets, with `U0 := u_l` and
`T_ref := theta_0`. That is a real derivation per physics (five of them), not a
guard, which is why it is filed rather than done alongside a rename.

Until then the workaround is exact and cheap: run `optimize_grid` under
`units: SI` (or CGS/custom), read the grid count it reports, and author a
lattice case with that grid directly.

## Related

- RESOLVED (September 2026): the planners hard-coded the temporal unit label
  `"s"` and the spatial label `"m"`, so an optimal plan under CGS or a custom
  system reported the wrong unit strings. `build_optimal_plan` now labels both
  axes with the resolved unit system's symbols, pinned by
  `tests/runtime/test_optimize_grid.py::test_plan_reports_the_unit_system_it_was_given`.
- RESOLVED (September 2026): four of the planners also overwrote
  `plan.unit_system` with `None`/`"SI"` inferred from `spec.char_length`. They
  pass the configured system through, pinned by the same test.
