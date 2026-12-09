---
kind: research
area: learned_closure
status: measured
opened: 2026-11-29
---

# What the learned closure speed-up measures: the paper's code and Neurde

**Status:** measured. One run on 2026-11-29 on one machine: an RTX 5090 (float64 at 1/64 of the
float32 rate) and a 32-core CPU, PyTorch 2.15.0 with CUDA 13.2. Neurde is at `0d96222d0`. The
paper's released code is at commit `e9b7663` of `JALB-epsilon/NeurDE`. The harnesses are
machine-specific and stay outside the repository. This note says what they time.

The paper reports a runtime probe: 499 Sod steps from step 500 take 0.74 s with the network
and 20.35 s with the Newton solve (case 1), and 1.55 s and 57.50 s (case 2). That is 27 and 37
times. This note asks where the factor comes from and what it is in Neurde.

## The paper's code

The released repository has no timing harness and no weights. The harness wraps the loops of
`SOD_solver.py` (Newton closure) and `eval.py` (network) and times 499 steps from step 500.
The network has the released architecture with random weights. Its cost does not depend on the
weights, and its rollout is not finite. Every row changes only the Newton implementation.

| Newton implementation                    | Case 1 [s] | Speed-up | Case 2 [s] | Speed-up |
| ---------------------------------------- | ---------: | -------: | ---------: | -------: |
| Paper, V100                              |      20.35 |       27 |      57.50 |       37 |
| Released code, eager                     |      14.66 |       29 |      23.28 |       47 |
| Released code, rest of the step compiled |      14.27 |       73 |      23.09 |      113 |
| Batched $3 \times 3$ inverse             |       5.66 |       29 |       8.97 |       45 |
| Same iteration on the GPU, float32       |       0.74 |      3.7 |       0.99 |      5.1 |
| Same iteration on the GPU, float64       |       0.78 |      3.9 |       1.09 |      5.5 |

The released Newton solve runs in NumPy on the CPU. It inverts the $3 \times 3$ Jacobians
through a sparse solve and copies the fields across the device at each step. The network runs
on the GPU. The two GPU rows keep the cap of 20 iterations and the global tolerance of $10^{-6}$.
They agree with the released code to $10^{-7}$.

## Neurde

Every row starts from the state of the numeric solver at step 500. A learned row loads the
weights of the closure study (width 32, and 64 for the transonic tube, `energy_softmax`, the dimensionless input map, relative
loss, trained on the mixture draw) and checks that they loaded. The step cost is the slope
between 100 and 400 accepted steps of one trajectory. The error is the relative $L^2$ distance
of the density at step 499 to a solve with `atol` $10^{-12}$.

| Sod ($3001 \times 5$), compiled, float64, GPU | ms per step | Density error |
| --------------------------------------------- | ----------: | ------------: |
| Subsonic, Newton, `atol` $10^{-6}$            |        1.80 |        2.4e-5 |
| Subsonic, Newton, `atol` $10^{-3}$            |        1.80 |        2.3e-2 |
| Subsonic, network                             |        0.81 |        2.2e-2 |
| Transonic, Newton, `atol` $10^{-6}$           |        1.95 |        1.3e-6 |
| Transonic, Newton, `atol` $10^{-3}$           |        1.95 |        1.2e-3 |
| Transonic, network                            |        1.20 |        1.3e-3 |

The warm-started solve takes about one iteration, so a looser tolerance buys no time. One
iteration from a cold start diverges at the first step, so that variant has no row.

| ms per step, GPU, compiled   | float32 Newton | float32 network | float64 Newton | float64 network |
| ---------------------------- | -------------: | --------------: | -------------: | --------------: |
| Sod, 15 thousand cells       |           1.80 |            0.72 |           1.80 |            0.81 |
| Sod, 150 thousand cells      |           2.07 |            0.78 |           2.86 |            3.33 |
| Sod, 1.5 million cells       |           5.78 |            4.81 |           21.5 |            31.4 |
| Cylinder, 150 thousand cells |           9.44 |            5.87 |           7.67 |           10.10 |

On the CPU at 15 thousand cells in float64 the Newton step takes 2.96 ms and the network step
takes 1.70 ms.

The float32 rows are timings. The accuracy of float32 is in this table. The error is the
relative $L^2$ distance of the density after 499 steps from the restart state to a float64 solve
with `atol` $10^{-12}$ and up to 100 iterations. The cylinder rows were run after the other rows,
on the same machine.

| Density error at step 499    | float64 Newton | float32 Newton | float64 network | float32 network |
| ---------------------------- | -------------: | -------------: | --------------: | --------------: |
| Sod subsonic, 15 thousand    |         2.4e-5 |         2.5e-5 |          2.2e-2 |          2.2e-2 |
| Sod transonic, 15 thousand   |         1.3e-6 |         1.7e-5 |          1.3e-3 |          1.3e-3 |
| Cylinder, 150 thousand cells |         2.2e-5 |         2.2e-4 |          1.7e-2 |          1.7e-2 |

## What follows

- The 27 and 37 times of the paper come mostly from the implementation of the Newton solve.
  The same iteration on the GPU gives 4 to 5 times.
- In Neurde the network is cheaper by 1.2 to 2.7 times in float32. In float64 it is cheaper
  only at 15 thousand cells and dearer from 150 thousand cells up, on this GPU.
- Float32 costs the Newton solve 1.0 times the float64 error on the subsonic tube, 13 times on
  the transonic tube and 10 times on the cylinder. The network's error does not depend on the
  precision, and the float32 solve stays 76 to 880 times below it.
- The network reaches the error of a loose solve. The solve has no cheaper point, so the
  comparison at equal accuracy is a network that is 1000 times less accurate than the default
  solve.
- Not measured: the float32 error of the larger Sod grids and of a rollout longer than 499 steps,
  a device with a full-rate float64 (Frontier), a network trained to the error of
  the default solve, and repeats of a row across builds. A row is the best of three rollouts of
  one build, so a difference of 10 percent is noise.
