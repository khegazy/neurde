---
kind: research
area: perf
status: measured
opened: 2026-10-14
---

# Precision below fp64: what the measurements say

**Status:** measured. Measured on `doubly_periodic/Re-50k_Ma-1en1_l-80_eps-5en2_r0-1` (256^2, D2Q9, analytic entropic
F closure, learned `entropy_root_deq` stability), fp64 teacher of 3000 steps, RTX 5090. Raw rows and scripts: probes that are not part of the repository. Rows that ran an AMP arm
before `37ee48fa0` (the 98 ms and cosine-0.99999 figures below) used a path in which `Normalize.to(dtype=float32)`
rewrote the model's `numeric.dtype`, so hints, alpha and the DEQ state ran in float32 despite `precision.dtype`; re-measure
them under [`PrecisionPolicy`](https://github.com/khegazy/neurde/blob/main/neurde/context/precision.py) before quoting them.
Related: [stability_training_loss_gradients.md](stability_training_loss_gradients.md) (loss and gradient behaviour).

## What is true

- **fp64 is the cost.** The 5090 runs fp64 at 1/64 of its fp32 rate, so a network in fp64 is 25-40x slower:
  `train_stability` 3650 ms/step (fp64) against 135 (fp32); `train_solver` with 15-step rollouts 4840 against 381 ms
  with fp64 physics and an fp32 network (peak 13.7 to 10.2 GB). A teacher `simulate` gains nothing from fp32 (host-bound,
  25 s either way) and drifts mass by 1.4e-4 over 3000 steps (fp64: 1e-14).
- **fp32 physics is not viable for solver training.** The learning signal (alpha - 2, about 1e-5, acting on the
  collision) is about 1e-8 of the state after 15 steps, against an fp32 error of 1e-4: loss 8600x off, gradient 21x off
  (cosine 0.989).
- **The loss hides a wrong gradient.** The pre-`PrecisionPolicy` fp32 and AMP paths gave gradient cosine -0.99
  against fp64 on `entropy_root_deq` with the loss matching to 1e-5: `predict_scale` cast `F`/`Feq` to the module
  dtype before the entropy residual (gains 1e10 and 1e3) and formed alpha = 2 + w tanh(y) in fp32 (alpha - 2 about
  1e-5 against an fp32 spacing of 1.2e-7), so the hints were a different function, not a noisy one. Keeping entropy,
  hints and alpha in the fields' dtype and only the conv stacks low gave cosine 0.99999 (loss 7e-7), also with the
  update block in bf16 and channels-last (98 ms/step, peak 4.6 GiB). Judge a precision change by gradient
  cosine and relative error against fp64 at shared weights and batch, never by the loss.
- **Emulated ladder on `minimal_compressible`** (op outputs rounded in fp64, so accuracy only; accumulation is
  better than a real fp32 kernel): backward and saved activations tolerate bf16-grade rounding (1.6-3 % gradient
  error); a forward in fp32 gives about 1e-5 state error but 8-14 % gradient error (amplified 1e4-1e6x); the
  Levermore `atol=1e-6` unrolled-Newton gradient is 86 % off the converged one. Learned closure training replaces the Levermore
  equilibrium, so the last row matters for simulation, not for network training.
- **The shipped AMP before the policy was a no-op over fp32 for the DEQ:** the update block (85 % of the step, TF32
  convs) stayed fp32 by design and only the small encoder ran in bf16; nchw/nhwc transposes were 28 % of the fp32
  step. After the policy, `mlp_departure` with bf16 AMP matches fp64 (valid 4.2e-5 against 4.3e-5) at half the
  peak memory (1.8 against 3.6 GiB), and `native_deq` with bf16 AMP runs at about 70 ms/step.
- **Solver loss at 2-step rollouts is the spectral term alone** (valid 2.07 = 1.34 + 0.45 + 0.28; every other term
  about 1e-9). `relative_spectral_error` is `log(|FFT| + dtype_eps)`, a noise-floor measure, so its value moves with
  dtype (2.07 in fp64, 9.7 with the old AMP path, 16 in fp32): judge precision effects on the physical terms.
- **Float32 matmul precision is `high` (TF32)** in [compile.py](https://github.com/khegazy/neurde/blob/main/neurde/solver/compile.py): an fp32 arm run
  under compile is contaminated; set `highest` for precision experiments.

## Weakly compressible flow in single precision: shifted populations (2026-11)

**Status:** done for the weakly compressible physics (`solver.shifted_populations: true`), measured on the
porosity channel. The populations are stored as `f - w` (Skordos, _Phys. Rev. E_ 48, 4823 (1993); Lehmann
et al., _Phys. Rev. E_ 106, 015308 (2022), Sec. 2.2 and Eq. 3), the density sum gains the rest, and the
polynomial equilibrium is built in the order of Lehmann's Eq. 3. In double precision a shifted run is the full
run to 1e-13 (tests: `tests/solver/lbm/test_shifted_populations.py`, `tests/simulations/test_porosity_packed_channel.py`);
the files record the whole populations.

What the first (full-population) single-precision runs did wrong was two things, not one. `porosity/packed_channel`
on seed 500 from step 300, 8000 steps, RTX 5090, error of the velocity against the fp64 run of the same case:

| Mach   | populations | matmul  | relative L2 of `u`            | of `rho - 1` |
| ------ | ----------- | ------- | ----------------------------- | ------------ |
| 0.0007 | whole       | TF32    | 0.66 (error against the data) |              |
| 0.0007 | whole       | highest | 0.50                          | 1.05         |
| 0.0007 | shifted     | TF32    | 1.1e-3                        |              |
| 0.0007 | shifted     | highest | **2.1e-4**                    | 1.3e-3       |
| 0.007  | whole       | highest | 1.6e-2                        | 2.0e-2       |
| 0.007  | shifted     | TF32    | 1.6e-2                        |              |
| 0.007  | shifted     | highest | **3.6e-4**                    | 3.6e-4       |

- **The shift** is what a low Mach number needs: the density fluctuation is 1.5e-4 at Mach 0.0007, which a
  population near its weight (spacing 6e-8 to 1.2e-7) loses to rounding. The pressure drop of the whole-population
  run was 0.9 against the data's 6.5.
- **TF32** was the other half: `ensure_torch_runtime` set `float32_matmul_precision = high` for every run, and the
  moments of the populations are matmuls, whose products TF32 rounds to 10 bits (a relative 5e-4): a
  1.6 % velocity error at Mach 0.007 even with shifted populations. A single-precision run now takes `highest`
  (`neurde/solver/compile.py`); the networks of a double-precision run keep `high`.
- Cost: 40 s against 109 s for the 8000 steps (2048 x 1024, fp64 at 1/64 of the fp32 rate on this GPU), half the
  memory of the populations.
- What it needs: the polynomial equilibrium; the BGK, MRT, regularized and recursive regularized collisions (the
  last one's central moments are about the momentum over the whole mass, `ModalRelaxation.rest_mass`); inlet /
  pressure outlet / wall / zero-gradient / convective outflow faces; halfway link walls; no turbulence closure and
  no learned stability model. Anything else is refused at build (`LBMSolver.store_populations_shifted`), not run
  on the wrong numbers: the entropic collision takes `log f` and KBC divides by `feq`, the grad wall and the
  continuum IBM reconstruct from the absolute populations, and the characteristic, Robin and Riemann faces belong
  to physics that have no shifted storage.
- Not done: the observable `density` is still `1 + sum f'` in the run's precision, so `rho - 1` carries the rounding
  of a number near 1 (1e-3 of the fluctuation at Mach 0.0007; Gray and Boek keep `rho - 1` as a variable of its
  own, which Lehmann found no gain from); 16-bit storage with 32-bit arithmetic (Lehmann's `FP32/FP16C`; Neurde has
  no storage dtype apart from the arithmetic one); the acoustic and shallow-water physics; the moment-encoded
  storage of Chen et al. (arXiv 2602.05295), which changes what the carrier holds.

## What to do

- Precision work on a component starts from a measurement of the correction's effect on the state at the training
  horizon against the dtype's eps: below that floor, the physics (not the network) stays fp64.
- Report steady-step peak memory: the first step of a run with `jac_reg` active includes the Jacobian capture
  (+2.4 GiB for torchdeq).
- Step time of an implicit model grows during training (Broyden iterations 2 to 18, 100 to 227 ms/step in the bf16
  arm): compare arms at equal step counts and report ratios.
- A gradient-fidelity run should assert `model.numeric.dtype == torch.float64`.
- The ladder code (per-component rounding, mantissa-cut `m<k>` formats, gradient cosine for a fixed random linear
  functional of the final populations) lived in a git-ignored probe that is not part of the repository and no longer
  imports (`apply_amp_to_model` left `neurde/training/amp.py`). Rebuild what is needed on `PrecisionPolicy`; the
  method (lower one thing at a time, score against all-fp64) is what survives.
- Not done: the `feat/transforms` port (delta label chart, Newton hint in double); `thermo_second_law` in solver
  mode reading `pred["F_collided"]`, which is not time-stacked, so `train_solver` on this case crashed at step 0
  with the shipped `doubly_periodic_turbulence` loss (see the loss note above; not re-run).
