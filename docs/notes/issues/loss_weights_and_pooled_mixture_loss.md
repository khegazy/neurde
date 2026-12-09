---
kind: issue
area: training
status: open
opened: 2026-10-15
---

# Loss weights are placeholders, and a pooled mixture loss favours one case

**Status:** open (2026-10-15). Nothing here is implemented.

## The loss terms

`configs/recipe/train_solver/default.yaml` still carries the weights the cases used to carry (0.1, 10, 100, 0.05), and
`configs/recipe/train_stability/default.yaml` the `weighted_mse` scale 1e-5 with `w_non_bgk` 1e5 for the DEQ family. They were moved faithfully when the loss became a recipe
and are placeholders, not tuned values.

Alex does not want multi-objective optimization that strays into PINN territory, and the weights must not be hand-tuned or
configurable scales, because the terms' contributions shift during training. Suggestions he was open to start from
arXiv 2509.14437.

## Directions (none tried)

- Constraints by construction (conservation through the parametrization) instead of penalty terms.
- One scale-free data loss, normalized by the target's scale. The vorticity MSE is the H^1 seminorm of the velocity error, so its
  weight is a length squared; which length is a question for the physicists.
- Inequality constraints with dual ascent; Kendall's learned log-variance weights; gradient-conflict methods (MGDA, PCGrad,
  Nash-MTL). Learning-rate-annealing and GradNorm are not hyperparameter-free; residual-based and self-adaptive weights are per
  point and are PINN-style.

## First step: measure, do not tune

A gradient-share experiment: the share of each term in the gradient norm over training, per recipe. It was proposed and not
approved or run. It says whether the placeholders matter before any redesign.

## A pooled loss over cases

`valid/loss` of a mixed run is the sample-weighted mean of the per-case mean squared errors, so the case whose target varies most
dominates it (Re-75k's alpha variance is ~400 times smaller than Re-50k's; see
[stability_model_does_not_beat_a_constant.md](stability_model_does_not_beat_a_constant.md)), and so do the best checkpoint and the
scheduler, which read it. The per-case values are reported (tracker, `valid_by_dataset.csv`); the training loss and the checkpoint
criterion are not per case. Candidates: normalize each case's loss by its own target variance, or select on the mean of the
per-case R^2. The same normalization is a candidate for the single-case loss above.
Related: [stability_training_loss_gradients.md](../research/stability_training_loss_gradients.md).
