---
kind: research
area: perf
status: measured
opened: 2026-10-29
---

# What a step costs after the October 2026 changes, and where it goes

**Status:** measured. The first round of changes it called for is in ("After the first round", below). A survey of the finite-volume and LBM families on the RTX 5090 (fp64, PyTorch 2.15.0+cu132, CPython
3.15), 2026-10-28, at `2a5c63a2d`. It replaces the "left, not re-measured" of
`lbm_step_host_syncs_and_launches.md`. Every number
comes from `scripts/perf_survey.py` unless it says "app"; the raw rows are what the script writes.

## How it was measured

`scripts/perf_survey.py CASE[::override|override] ...` runs each case and mode (`launch.compile` true and
false) in a child process, from a cold Inductor cache. A child steps the case, then times two rollouts from the
initial condition, of 300 and of 400 accepted steps, and reports the slope: the cost a step has between step
300 and step 400. (The first survey measured steps 50 to 100 and was wrong where the cost changes as the flow
develops: the scramjet is 16.6 ms there and 49.8 ms at step 300 to 400.) For a compiled run the `torch.profiler`
totals of the two rollouts, subtracted, give the kernels a step launches, the GPU time they sum to and the
heaviest. The big case (`cylinder_dugks`) is measured with the real app at steps
300 to 400 (`neurde.apps.simulate`, `runtime_logging.every_n=100`). A launch-bound case varies by about 15 % from
one run to the next (`sod/default` 8.6, 9.0, 9.5, 11.1 ms in four children): read the ratios, not the digits.
`nsys` (`scripts/nsys_profile.sh`, NVTX stages) gives the stage split of a few.

## Finite volume

ms per accepted step, `launch.compile=true` / `false`; kernels a step compiled. `mp5` is the default
reconstruction, `van_leer` the paper's.

| case                                                  | reconstruction | compiled | eager | kernels | GPU busy |
| ----------------------------------------------------- | -------------- | -------- | ----- | ------- | -------- |
| `sod/default` (1-D, 600 cells)                        | `mp5`          | 9.0      | 42.0  | 875     | 0.18     |
|                                                       | `van_leer`     | 4.6      | 18.7  | 626     | 0.28     |
| `sod/default`, semi-Lagrangian                        | `mp5`          | 7.7      | 14.2  | 1118    | 0.25     |
|                                                       | `van_leer`     | 6.5      | 10.2  | 1020    | 0.25     |
| `isentropic_vortex/default` (100 x 100)               | `mp5`          | 18.3     | 93.4  | 1605    | 0.75     |
|                                                       | `van_leer`     | 15.9     | 39.5  | 795     | 0.67     |
| `compressible_mhd/orszag_tang_dugks` (256 x 256)      | `mp5`          | 56.1     | 221   | 2152    | 0.9      |
| `compressible_mhd/orszag_tang_sl`                     | `mp5`          | 24.0     | 59.7  | 2570    | 0.85     |
| `flow_around_objects/cylinder_dugks` (500 x 300), app | `mp5`          | 1210     |       |         | 0.88     |
|                                                       | `van_leer`     | 540      |       |         | 0.86     |

Cold compile (first steps): `sod` 28 to 44 s, the vortex 48 s,
`cylinder_dugks` 103 and 145 s.

- **`mp5` costs 1.7 to 2.3 times the step of `van_leer`** wherever the reconstruction is the work: the
  face-flux step (`sod` 1.9, the vortex 1.2, `cylinder_dugks` 2.2), eager more (`sod` 2.2, the vortex 2.4).
  The radius-2 stencil has 14 states in 2-D against 8, and the profile kernel is its own
  cost (next).

### What dominates

Kernel summaries of the compiled runs (ms a step, launches a step):

| case                            | kernel                                                                                  | ms   | share |
| ------------------------------- | --------------------------------------------------------------------------------------- | ---- | ----- |
| `orszag_tang_dugks`             | the MP profile, `triton_poi_fused_abs_add_bitwise_or_eq_gt_le_maximum_minimum_...` (80) | 37.3 | 62 %  |
| `cylinder_dugks`, `mp5`         | the MP profile (252)                                                                    | 173  | 16 %  |

The MP kernel is one fused function (`monotone_terms`: the polynomial, two `mp_limit`s, the profile terms) and
runs at about 0.5 ms a launch on a million elements, which is fp64 flops, not bandwidth (the 5090 runs fp64 at
1/64 of fp32). By reading it, not measured: the two `mp_limit` calls of a cell compute four `minmod4`
where two are the same (the second differences of the reversed window are those of the window swapped:
`curvature_high` of the low face is `curvature_low` of the high face and the other way round), and the face
values are formed through the profile terms where five multiply-adds of the cells give them.

### The semi-Lagrangian read was eager (compiled since: see the end)

`FluxRead.sweep` was not compiled; only the kernels inside it were (the profile). The compiled step is 1.0 to 1.2 times faster than the eager one in 1-D (`sod` SL, 7.7 against 14.2 ms with
`mp5`), against 4 to 5 times for the face-flux step. A compiled call of the per-population
flux (`compiled_method`, as the face pass does) is the obvious change.

## LBM

ms per step, compiled / eager (kernels a step compiled). The first survey of 2026-10-12 had no compile flag recorded;
its numbers are in the last column for the cases that ran.

| case                                                   | compiled   | eager    | kernels | GPU busy | 2026-10-12 |
| ------------------------------------------------------ | ---------- | -------- | ------- | -------- | ---------- |
| `lodi/angular_wave`                                    | 7.0        | 18.2     | 994     | 0.42     | 7.2        |
| `engines/scramjet`                                     | 49.8       | 507      | 3946    | 0.69     | 10.2       |
| `ibm/sphere_link_wall`                                 | 2.85       | 8.5      | 214     | 0.23     | 26.8       |
| `doubly_periodic/Re-100k_...` (512^2)                  | 2.0        | 5.4      | 111     | 0.28     | 9.9        |
| `taylor_green_vortex/Re-50k_Ma-1en1` (512^2)           | 1.96       | 5.35     | 111     | 0.65     | 9.7        |
| `kolmogorov/Re-50k_Ma-1en1`                            | 1.41       | 4.7      | 101     | 0.34     | 7.3        |
| `acoustic/xia-layered`                                 | 2.8        | 6.0      | 168     | 0.74     | 6.3        |
| `acoustic/dipole`                                      | 1.5        | 3.3      | 149     | 0.54     | 5.7        |
| `acoustic/double_slit`                                 | 1.6        | 1.9      | 169     | 0.11     | 3.8        |
| `flow_around_objects/cylinder_acoustic`                | 2.2        | 3.1      | 226     | 0.16     | 2.6        |
| `sod/subsonic`                                         | 2.35       | 7.75     | 279     | 0.30     | 1.9        |
| `sod/lbm_1d`                                           | 2.2        | 3.9      | 243     | 0.18     | 1.8        |
| `mhd/orszag_tang_vortex`                               | 0.63       | 0.83     | 45      | 0.20     | 0.71       |
| `compressible_mhd/orszag_tang_vortex`                  | 1.04       | 1.62     | 88      | 0.16     |            |
| `acoustic/mvp`                                         | 0.68       | 0.66     | 43      | 0.17     | 0.85       |
| `shallow_water/test_run`, `bump`                       | 0.64, 0.61 | 1.4, 1.8 | 38      | 0.1      |            |
| `taylor_green_vortex/Re-1600_Ma-1en1_3d` (64^3, D3Q27) | 3.96       |          | 114     | 0.80     |            |
| `homogeneous_isotropic_turbulence/Re-50k_Ma-1en1_3d`   | 42.5       |          | 120     | 0.94     |            |

Most of the LBM is as fast as the notes left it or faster (the 2-D periodic entropic cases 5x, the sphere 9x, the
Kolmogorov flow 5x). The cases that are not:

- **The scramjet is 50 ms (507 eager)**, three times its early steps; the first survey's 10.2 ms was early.
  Unexamined.
- **Collisions, 3-D Taylor-Green 64^3 (compiled):** BGK 1.14, regularized 2.02, KBC 2.02, recursive
  regularized 4.08 ms. The cutlass GEMM of the Hermite projection is 0.5 to 0.9 ms of each (a K of 3 to 10
  on 262k cells, the tiny-K GEMM of `neurde-performance`), and in every step the macros kernel
  (`triton_per_fused_div_index_lift_fresh_mul_select_sub_sum_...`, a persistent reduction over the 27 nodes) is
  0.44 of the 1.14 ms of BGK, against 0.04 ms of memory traffic.
- **The subgrid closures (same case, BGK):** Smagorinsky +0.53 ms, Vreman +1.15, dynamic gradient
  Smagorinsky +1.36, sigma +2.0, **WALE +2.8 (3.5 times the step without it)**. Smagorinsky is the only one that
  reads the stress it already has. The others take the velocity by an einsum over the nodes (a cutlass GEMM,
  0.35 ms), the gradient by nine rolls, and their invariants through `einsum("zik...,zkj...->zij...")` and
  `sum(dim=(1, 2))` over stacked 3 x 3 tensors: WALE's one fused kernel is a persistent reduction of
  1.7 ms (`triton_per_fused_add_clamp_min_diagonal_div_mul_permute_pow_...`), with three fractional `pow`s in
  fp64. Unrolled products of the entries, `first_moment_of_nodes` for the velocity and square roots for the
  powers is the form the rest of the solver already takes (`neurde-performance`, item 7); nothing is changed.

## After the first round (2026-10-29)

Same harness (`--start 300 --steps 100`, compiled, cold cache), ms a step, before (the tables above) and after:

| case                                              | before | after    | what changed                                                                              |
| ------------------------------------------------- | ------ | -------- | ----------------------------------------------------------------------------------------- |
| `sod/default`, semi-Lagrangian, `mp5`             | 7.71   | 6.09     | the flux read of a population is compiled                                                 |
| `compressible_mhd/orszag_tang_sl`                 | 24.05  | 19.19    | same                                                                                      |
| `compressible_mhd/orszag_tang_dugks`              | 56.14  | 47.53    | the MP constraint shares its curvature bounds between the two faces of a cell             |
| 3-D Taylor-Green, BGK                             | 1.14   | 1.03     | (noise)                                                                                   |
| + Smagorinsky                                     | 1.67   | 1.53     |                                                                                           |
| + WALE                                            | 3.97   | **1.84** | the invariants of the velocity gradient are products of its entries, one pointwise kernel |
| + Vreman                                          | 2.29   | 1.77     | same                                                                                      |
| + sigma                                           | 3.15   | 1.88     | same                                                                                      |
| + dynamic gradient Smagorinsky                    | 2.50   | 2.28     | same, its reductions                                                                      |

- **The semi-Lagrangian read** is `FluxRead.population_flux`, compiled like the methods of the face pass
  (`compiled_method`); the compiled step is 1.2 times faster than before, not the 4 to 5 times of the face-flux
  step.
- **A test of a compiled step of a finite-volume solver sets `solver.compile_active`**: `_single_step_physics_enter`
  scopes the compile for the candidate step from it, and an outer `compile_scope(True)` is overridden to false inside.
- The profile kernel of `mp<K>` saves two of its four four-way minmods and the second differences by
  computing the curvature bounds of a cell once for its two faces (`mp_limit` takes both faces).

## What is launch-bound and is not worth more

The small LBM cases (`mvp`, `mhd/orszag_tang_vortex`, shallow water, `sod/lbm_1d`, `double_slit`,
`cylinder_acoustic`: 0.6 to 2.2 ms, GPU busy 0.1 to 0.3) and finite-volume `sod` (9 ms, busy 0.18) cost their launches
and their host reads. The notes' rejected experiments stand (CUDA graphs, whole-step compile).

## Ranked

By the share of a step a change reaches and how sure the cause is:

1. **The semi-Lagrangian sweep, compiled**: done (1.2 times faster).
2. **The MP profile kernel**: the shared curvature bounds are done (15 % of the Orszag-Tang step); the kernel is
   still fp64-flop bound.
3. **The subgrid closures** done; **the tiny-K GEMMs of the collisions** in 3-D, not.
4. **THINC's detection** (`high_order_reconstruction.md`): found once per cell from the macros, it costs a third
   of what the per-population one does.

## Not measured

Peak memory (the first survey's rollout recorded its forecast and OOMed three cases; the corrected one was not
repeated for every case), fp32, a decomposed run, the IO of a recorded run, training steps, and `ncu` for any
kernel (the fp64-bound reading of the MP kernel is from its time per element, not from counters).
