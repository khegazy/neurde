---
kind: plan
area: models
status: proposed
opened: 2026-10-01
---

# Premise

**Status:** proposed. The LBM-inspired transformer below has a first form in the repository, `surrogate=kinetic_transformer` (see [windowed-surrogates.qmd](../../learned-closures/windowed-surrogates.qmd)). Its transport is a flux over a window and its collision is a projection onto the kernel of the moments. It reads one frame of observables and conserves the mass and the momentum of the grid. Its scaling and its rollouts are not measured.

Our thesis is that a completely general operator is not capable of accurately modeling physics, and that implicit physics
bias (in this case the Boltzmann equation through LBM) is a necessary feature for accurate, conservative models. The goal
is a model whose implicit bias is more general than a learned closure's (the learned_closures and the entropic stability
models are specific to one closure form each) and that shows neural scaling.

The surrogates that exist are the operators the thesis argues against, kept as the baseline: `neurde/solver/surrogate/models/`
holds `block_cnn.py` and `fno.py`, and the block-CNN study is in [windowed-surrogates.qmd](../../learned-closures/windowed-surrogates.qmd).
Conservation is not enforced in them, which is a problem for long rollouts.

## Ideas

- LBM inspired Transformer
  - This comes from suggestions by my coworker and exists at a higher level than learned_closure and, rather than modelling a single component of the LBM process, replaces the whole problem with a transformer, where:
    - attention (the linear combination) corresponds to the streaming step of LBM
    - collision (the local nonlinear component) corresponds to the feed-forward network

This idea is pretty high level, so the specific math and mapping of components to one another such that they are correct will require some work, but this is the best idea we have had so far, and is much more general than any of the ones we have tested so far and, hopefully, will have much better properties in terms of training and neural scaling.
