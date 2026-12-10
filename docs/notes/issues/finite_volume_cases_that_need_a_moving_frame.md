---
kind: issue
area: finite-volume
status: open
opened: 2026-12-08
---

# Finite-volume cases that need a frame moving with the gas

**Status:** open. The finite-volume solver puts the nodes of a cell on the lattice's own
nodes (the fixed gauge). Cases whose temperature or Mach number reaches far from the
lattice's reference temperature cannot resolve the gas on those nodes.

## Summary

Ten case files stay in `simulations/` and do not run to the end of a short rollout. The
cases were run for 150 steps on the GPU.

| Case                              | What happens in 150 steps                                        |
| --------------------------------- | ---------------------------------------------------------------- |
| `sedov/default`                   | the step falls to its floor: 57 rejects, stop at step 92         |
| `sedov/kallikounis_2022`          | `ZeroDivisionError` in the matched moments before the first step |
| `strong_shock/default`            | 19 rejects                                                       |
| `oblique_riemann/strong_shock`    | 20 rejects                                                       |
| `double_mach_reflection/default`  | 17 rejects, then non-finite states                               |
| `flow_around_objects/cylinder_sl` | 9 rejects, speed of 12                                           |
| `isentropic_vortex/fast`          | 7 rejects                                                        |
| `lax/default`                     | 7 rejects                                                        |
| `shu_osher/default`               | 6 rejects                                                        |
| `rmi_heavy_to_light/default`      | 5 rejects                                                        |

A reference run of the same cases with a frame that follows the gas gives 0 rejects, except
`sedov/default` (7). The other finite-volume cases ran with 0 rejects in 150 steps.

## What would fix it

A gauge whose nodes follow the velocity and the temperature of each cell. `Gauge` is the
seam: a second implementation of `Gauge` and of `FrameMap` adds it.

## Tests

`tests/simulations/test_case_smokes.py` skips these cases by name until the gauge exists.
