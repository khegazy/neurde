---
kind: research
area: stability
status: measured
opened: 2026-11-10
---

# The DEQ Jacobian probe: accuracy, cost, reach

**Status:** measured (2026-11-10) on `neurde/solver/lbm/stability/deq_jac.py`, documented in
`docs/learned-closures/stability.qmd` ("Jacobian penalty"). Not measured: any effect on a trained stability model (no
stability dataset on the machine), NCCL / GPU DDP, and whether `torch.func.jvp` graph-breaks inside a
compiled model.

## Accuracy

On the update block of `entropy_root_deq` at its fixed point (hints held), against the exact autograd
Jacobian: the probe's mean is 24.46 ± 0.06 where the exact value is 24.38, and the cosine of its penalty
gradient to the exact one is 0.9997–1.0000. Under bf16 autocast it reads the exact value (5.9e-9). Under
`torch.compile` the probe ran in a test harness with a matching gradient. A penalty evaluated after the DDP
forward matches the hand-averaged reference on 2 gloo ranks (CPU).

The probe is the Jacobian of the map with the physics hints held, the Jacobian the implicit gradient uses.
Letting the hints follow `y` reads 8.10 where the held-hint value is 0.79.

## Damping

`entropy_root_deq` damps inside its update block, `g = (1 - λ) y + λ f`; `native_deq` damps in the solver loop.
The probe takes `f` for both. The implicit gradient `(I - J_g)^-1 ∂g/∂θ = (I - J_f)^-1 ∂f/∂θ` is the same for
every λ (to 1e-15). `||J_g||_F^2 / d` has the constant floor `(1 - λ)^2` (0.81), a trace term
`2λ(1 - λ) tr(J_f) / d`, and weighs `||J_f||^2` by `λ^2`.

## Cost (RTX 5090, `entropy_root_deq`)

Training step, batch 16 at 256², AMP: 4041 MiB peak without the probe, 4806 MiB on a step that scores it;
+71 ms on that step (the `jvp` of the map 25 ms, the hints at `z*` 4 ms; one map evaluation without gradient
is 9 ms). At `every_n_steps: 100` the average is +0.7 ms/step.

LBM rollout with `entropy_root_deq` as the stability model (doubly periodic entropic BGK, batch 4, fp64,
eager, nothing scoring the probe):

| grid | ms/step | peak MiB |
| ---- | ------- | -------- |
| 128² | 38.4    | 1011     |
| 256² | 216     | 3998     |

Attaching the probe keeps one step's encoder output alive until the next step overwrites `deq_info`:
+166 MiB (4 %) at 256² batch 4, no time.

## Large `J`

Weights driven by Adam up the exact `||J_f||_F^2 / d` (CPU, fp64, 8² grid, batch 2, `d = 128`) to 160
(`σ_max` 36), and up `σ_max` to 30 (`||J_f||_F^2 / d` 79):

- The probe's mean is within 0.1–1.7 % of the exact value at every level. One draw has relative spread
  0.24–0.35 (the theoretical `sqrt(2 Σσ^4) / Σσ^2`); its gradient cosine to the exact gradient is 0.98–0.99,
  that of eight draws 0.996–0.999.
- Adam on the probe (one draw per step) takes 160 to 0.10–0.19 in 50 steps, as Adam on the exact value does
  (0.10–0.17); from 79 to 0.009 (exact: 0.007) in 300.
- The solve stops short in these regimes (2–24 iterations, residual 0.2–3): the penalty is read at an
  unconverged state.
- A convolutional map has its spectrum spread over the Fourier modes, so `||J||_F^2` is not carried by one
  singular value. A map with spatially varying hints could be, and one draw would then spread by up to 1.4×
  its mean. Not constructed.

## Reach of the gradient

With `activation: relu` the map is piecewise linear in the encoder's injection, so
`∂(||J||_F^2) / ∂injection` is exactly 0: the penalty's gradient reaches the update network only, and the
encoder is trained through the prediction loss. `gelu` reaches both (checked on the three models that have
an encoder).

## Implicit step

torchdeq's implicit step evaluates the map at `z*` once in the forward and once in the backward; the probe's
`jvp` computes its own primal, 9 ms of its 29 ms per scoring step (0.1 ms/step at `every_n_steps: 100`).
