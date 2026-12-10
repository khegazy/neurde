---
kind: research
area: perf
status: measured
opened: 2026-10-14
---

# What an LBM step cost on the GPU, what was taken out, and what is left

**Status:** measured. The measurements below are from the RTX 5090, fp64, with the commits listed;
what was left was re-measured on 2026-10-28 in `step_cost_survey.md`, which finds the cylinder at 12.9 ms a
step (3.7 before `84ac688b0`, the ghost-wall commit) and the costs of the new collisions and subgrid closures. The raw tables (per-kernel profiles, the
cross-case survey) come from a probe that is not part of the repository.

## What was true

On the 500x300 cylinder (`fixed_equilibrium` interior, Grad isothermal wall, Levermore closure)
the step was host-bound: about 3700 kernel launches and about 100 host syncs per step, 26-29 ms
whether `launch.compile` was on or off. The device was idle most of the time, so kernel time and
ms/step disagreed. The sources, in the order they paid:

| Source                              | Mechanism                                                                                                                                              | Fix                                                                                                                                                                                                                                                                                                                | Commit                   |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------ |
| Obstacle post-stream                | solved the equilibria on the whole grid for about 1 % of the cells, 63 % of the step                                                                   | `BaseEquilibrium.at_cells`, `cell_local` ([base_equilibrium.py](https://github.com/khegazy/neurde/blob/main/neurde/equilibrium_closures/base_equilibrium.py)); 26.5 to 12.5 ms in the real app, trajectories equal to 1e-16                                                                                        | `866281449`              |
| Newton step                         | tiny-K fp64 GEMMs (K = 3-4, about 9 channels, 150k cells) run about 10x above the memory floor                                                         | the body written over unrolled channels, one cell per element, compiled: 6x on residual plus Jacobian; unrolled 3x3 Cholesky; `histc` percentiles instead of `kthvalue` (330 us per call)                                                                                                                          | `4e6194dd4`              |
| Per-step host syncs                 | boolean-mask writes, `nonzero`, a CPU `arange` index into a CUDA tensor, `torch.tensor(python_float, device=cuda)`, `.item()` statistics               | cached static facts, `PendingSample` ([metrics.py](https://github.com/khegazy/neurde/blob/main/neurde/simulation/metrics.py)); about 70 of 100 syncs removed                                                                                                                                                       | `4e6194dd4`, `7288521dc` |
| Compaction of finished Newton cells | a chunk iterates every cell, and 60-96 % are done after one warm-started iteration                                                                     | `compact_fraction`, `compact_min_cells` ([driver.py](https://github.com/khegazy/neurde/blob/main/neurde/utils/newton/driver.py)); 9.5 to 4.8 ms at 1M cells, nothing on the host-bound cylinder                                                                                                                    | `e59679718`              |
| Stream gather                       | the default gather compiled to an index_select over `(1, Q, *grid)` int64 tables: 15.3 ms at 64^3 D3Q27 against a 0.07 ms floor                        | one flat int32 pull table per tap (`flat_pull_index`, `pull_flat`, [gather.py](https://github.com/khegazy/neurde/blob/main/neurde/solver/lbm/stream/gather.py)); 0.1 ms                                                                                                                                            | `bef77fd87`              |
| First moment                        | `tensordot` over Q is a tiny-N cutlass GEMM (860 us at 801^2 D2Q9), and Inductor fuses a gather into a `sum` consumer as a 865 us persistent reduction | unrolled adds of channel slices, one pointwise kernel, 23-25 us ([moments.py](https://github.com/khegazy/neurde/blob/main/neurde/kinetic/moments.py))                                                                                                                                                              | `bef77fd87`              |
| Walls                               | a clone of the whole field and a device sync per channel group per step                                                                                | every link read and written at once through positions in `dist.reshape(B, Q*cells)` (`offsets`, `write_links`); sphere 9.8 to 3.8 ms, double_slit 3.5 to 1.9 ms                                                                                                                                                    | `fafe01914`              |
| Product-form entropic equilibrium   | a per-channel tensor exponent (`pow`, exp/log over Q channels)                                                                                         | on integer links the exponent is -1, 0 or 1: pick the factor per axis; dipole 4.2 to 1.9 ms                                                                                                                                                                                                                        | `fafe01914`              |
| Entropic stability solve            | each Newton iteration ran 16 halvings of `project_alpha_positive_populations` plus a host read; 2100 launches, 8 ms GPU per step at 512^2              | per-cell admissible window `[lo, hi]` of alpha in closed form (`AlphaWindow` in [entropy_root.py](https://github.com/khegazy/neurde/blob/main/neurde/solver/lbm/collisions/entropic/numeric/entropy_root.py)), compiled chunks of 2 with one host read each; doubly periodic 10.0 to 3.3, D3Q27 TGV 33.5 to 7.6 ms | `47949beaa`              |
| Constant inlet state                | the freestream equilibrium was solved every step                                                                                                       | memoized by `at_cells(given=, key=)`; cylinder 5.97 to 4.31 ms                                                                                                                                                                                                                                                     | `866281449`              |

Rules that held across these, in case the work resumes:

- The compiled entropic solve must take the `vectorized` form whatever `entropy:` says
  (`configs/stability/analytic/entropic.yaml` defaults to `sequential`): the unrolled D3Q27 kernel
  is 22 ms against 2 ms and compiles 5x slower.
- Entropic cases move by 1e-11 to 4e-8 after any fusion change (the root tolerance is
  sqrt(eps)): judge them by old-versus-old noise and by growth over the steps, not by bitwise equality.
- Host hooks that recompute moments outside `Simulator.step` (`advance_runtime_control`) run outside
  `compile_scope` unless wrapped in `solver.kernel_compile_scope()`.
- Removing syncs pays only until the step is GPU-bound; expect about 10 %, not the sync ratio.

## The `random_modes` forcing law (RTX 5090, forced HIT script, D3Q27 BGK, float64)

The law cost 2.6 to 11.5 ms a step more than the linear one, in eager and compiled runs alike. It made 26.9
host syncs a step (the linear law 6.9): `.item()` on dt and on the stored step, a finiteness and a
solenoidality check of the state it was handed, a carrier positivity check, and a pageable
host-to-device copy of the Philox draw, which `copy_` follows with a stream synchronize. It also
reconstructed its 16-mode field twice a step (the velocity that ends step n and the source that starts
step n + 1 read one state) with a 16-iteration loop of ~15 launches (several grid-sized temporaries per mode).

What changed: `dt` and the step are host numbers (nothing is read back); the state's checks run in
`load_checkpoint_state`; the decay and innovation scale are host floats; the innovations are drawn and
uploaded for 64 steps at once; the field is one matrix product over per-axis phase tables, kept for the next
call with the same coefficient tensor. ms/step, mean [min-max] of three interleaved runs:

| grid  | eager before       | eager after         | eager linear | compiled before    | compiled after      | compiled linear |
| ----- | ------------------ | ------------------- | ------------ | ------------------ | ------------------- | --------------- |
| 32^3  | 4.05 [3.72-4.71]   | 1.28 [1.21-1.39]    | 1.17         | 3.52 [3.47-3.55]   | 1.03 [1.00-1.06]    | 0.92            |
| 64^3  | 7.03 [6.85-7.31]   | 4.68 [4.36-4.94]    | 4.42         | 4.06 [4.01-4.12]   | 1.74 [1.47-2.28]    | 1.49            |
| 128^3 | 51.1 [51.10-51.15] | 40.28 [40.26-40.29] | 40.01        | 21.8 [21.78-21.84] | 10.71 [10.70-10.72] | 10.35           |

Syncs a step: 26.9 to 6.9 eager (23.9 to 3.9 compiled), the linear law's own count; the law's own are 0.02
(one block upload per 64 steps). The step and the law agree with the old ones to 1e-15 (float64, 20 steps,
CPU and GPU).

**Compiling the law.** With the syncs gone the law compiles inside the LBM step: Dynamo guards the
integer step once (`step == 0`), then takes it as a variable, so there are ~10 recompiles in the first two
steps, none after, and the cold compile is unchanged (about 12 s for the whole step). It gains 0.4-0.7 ms a
step at 32^3 and 64^3 over keeping it out, and equals the linear law. The earlier "compiled is much worse"
(173 ms at 128^3) was not recompiles: Inductor fused the 16-mode chunk loop into one pointwise kernel
(`triton_poi_fused_add_cos_mul_permute_select_sin_slice_sub_unsqueeze_view`) that recomputes the cos and sin
of every mode's phase for every output element, ~80 ms a call. The matrix-product form has no such kernel.
The host RNG stays a `torch.compiler.disable`d call (one graph break), as does the rank reduction.

## Measured and rejected

- **Pinned host buffer with `non_blocking` for the Philox upload**: per step it costs 0.639 ms against 0.662
  for a pageable per-step copy and 0.632 for a pageable block of 64 steps (a host-bound loop of 120 small
  kernels over 32^3, best of 7), so the block form stays (it needs no device branch).
- **CUDA graphs on the Newton kernels** (one graph per cell count, cloned outputs): 7.13 against
  7.14 ms/step on the cylinder. The host time is the `.tolist()` waiting on the GPU, and
  collide plus advect is already one Dynamo graph of about 19 launches. A graph on a function
  called twice per step at one shape raises "accessing tensor output of CUDAGraphs that has been
  overwritten"; clone the outputs. Dropping the per-chunk convergence read would buy graphs at the
  price of fixed-count wasted work; not done.
- **Whole-step `torch.compile`** (domain faces, post-stream, post-advect, collide/advect, with the
  `@torch.compiler.disable` markers removed): 94 graphs and 43 breaks in 6 steps, still
  recompiling at 835 ms/step after a 25 s cold compile. Thirty of the breaks are the Levermore
  Newton chunk's host read (intrinsic); the rest are the FLOP accumulator, the IBM and body-force
  syncs, `unique`/`nonzero` and one `.item()` in the freestream path. About 1.5 ms of glue is left in a
  4.3 ms step, so the phases stay eager.

## Left

`step_cost_survey.md` re-measured the step and supersedes what this note listed as left.

## How it was measured

- ms/step in the real app: `(Rollout finished in - first accepted step complete in) / (N - 1)`, or
  `(t_4000 - t_1000) / 3000` with a fresh `TORCHINDUCTOR_CACHE_DIR`, with `io.save_results=false`
  (the async writer costs about 30 ms/step on the cylinder and hides any solver gain). In-process:
  warm both rollout lengths, best of three per length; a cold second length gave 62 ms for a 4 ms step.
- Syncs: `torch.cuda.set_sync_debug_mode("warn")` with a `warnings.showwarning` hook tallying the
  innermost `neurde/` frame. Graph breaks: `TORCH_LOGS=graph_breaks`.
- A `save_results=False` rollout stacks every step's populations on the device (4.75 GiB at 64^3
  D3Q27 x 90 steps): the OOM at large grids is the harness, not the solver.
- GPU-side savings on a launch-bound step show only at a grid where the step is GPU-bound; judge by
  the real app there.
