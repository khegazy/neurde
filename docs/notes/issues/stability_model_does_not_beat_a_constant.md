---
kind: issue
area: training
status: open
opened: 2026-10-15
---

# The stability MLP does not beat predicting a constant

**Status:** open (2026-10-15). Found while testing mixed pretraining; it is independent of mixing. Alex already planned to
reassess the stability models.

## Measured

`train_stability model=stability_mlp` (and the `_tau` / `_reynolds` variants) on Re-50k and Re-62.5k doubly periodic at 256^2
and Re-75k at 512^2, 4 epochs (3728 steps), 256 evenly spaced validation samples per case (the 0.6-0.7 time split, frames from
20 on). Loss is the plain mean squared error of `stability_scale` (alpha).

| Arm                                  | Re-50k   | Re-62.5k | Re-75k   |
| ------------------------------------ | -------- | -------- | -------- |
| predict the case's own training mean | 3.215e-9 | 6.932e-9 | 8.3e-12  |
| no conditioning, seed 2025           | 3.223e-9 | 6.937e-9 | 1.42e-11 |
| no conditioning, seed 7              | 3.221e-9 | 6.933e-9 | 1.67e-11 |
| tau (`time_scale`)                   | 3.225e-9 | 6.937e-9 | 2.22e-11 |
| Re                                   | 3.223e-9 | 6.941e-9 | 1.97e-11 |

The first row is the variance of alpha on those samples, so every arm explains none of it on Re-50k and Re-62.5k (R^2 between
-0.003 and 0.000) and is worse than the case's own mean on Re-75k. The seed-to-seed spread on Re-75k (1.4 to 1.7e-11) is as
large as the gap between arms, so the conditioning ablation says nothing yet. (An earlier statement that the model was
about 5% better than a constant came from a rougher baseline and was wrong.)

alpha is 2 (the BGK value) to about 1e-4: validation min/max 1.99878 / 2.00107 on Re-62.5k, mean 1.999997. The tau of the
three cases is 0.50089 (50k, 256^2), 0.50071 (62.5k, 256^2), 0.50118 (75k, 512^2). Re-75k's variance is 400 to 800 times
smaller than the others', so the pooled `valid/loss` is the other two cases.

## Not known

- Whether alpha is predictable from (F, rho, u) at all. It is a function of the non-equilibrium part, which `F` carries only
  through an equilibrium the net would have to learn; `models/stability_mlp_fneq.yaml` reads it directly (not run here).
- Whether the target needs another scale: the loss is on raw alpha while the learnable part is ~1e-4 of it, most of it in rare
  cells. The front end fits a chart scale (1.79e-5 in the 2-case run) but the loss is not normalized by the target variance.
- Whether the DEQ stability models do better (they were not run on this data).

## Next

Report validation R^2 against the case's own mean (not raw MSE) so runs are comparable across cases, then try `stability_mlp_fneq`
and a variance-normalized loss before repeating the conditioning ablation. The ablation arms and models
(`stability_mlp_tau`, `stability_mlp_reynolds`) are ready.
Related: [stability_training_loss_gradients.md](../research/stability_training_loss_gradients.md),
[loss_weights_and_pooled_mixture_loss.md](loss_weights_and_pooled_mixture_loss.md).
