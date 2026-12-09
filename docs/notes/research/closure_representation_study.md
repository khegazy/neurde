---
kind: research
area: learned_closure
status: measured
opened: 2026-11-29
---

# What the output form, the input map and the loss do to a learned closure

**Status:** measured. One study, run on 2026-11-28 and 2026-11-29 on one RTX 5090, with the
closure code after the weight-floor fix `2290d25c9`. It trains the pointwise `mlp` closure of the energy
population $G$ against the Levermore solve. The scripts are machine-specific and stay outside
the repository. This note records what they measured.

The question: the paper trains `exponential` with raw inputs and a squared-error loss. Does a
different output form, input map or loss change the error, and does it change whether the
closure survives a rollout?

## Setup

- **Problems.** Three cases of the paper: the subsonic Sod tube (width 32), the transonic Sod
  tube (width 64) and the cylinder (width 32). Each problem fixes its $\gamma$, its lattice
  shift and its weights.
- **Network.** The `mlp` method of Neurde, four layers of the problem's width in each branch,
  GELU, AdamW, 40 000 steps of 4096 states, cosine learning rate from 1e-3 to 1e-5, float32.
- **Label.** The exact Levermore $G$ of each state, from the Newton solve of the repository.
- **Arms.** Four output forms (`exponential`, `density_exponential`,
  `density_weighted_exponential`, `energy_softmax`), two input maps (`raw` and
  `compressible_dimensionless`) and two losses (`mse` and `relative_l2`). Each arm has 3 seeds.
- **Draws.** The training states come from one of two draws.
  - **A:** the states of the flow itself, from the training window of its simulation.
  - **B3:** half uniform over the support of the closure with an edge ratio below 0.9, half
    random Riemann states. B3 never sees the shock tube or the cylinder.
- **Panels.** Three panels of exact labels score each network. Panel 0 is uniform over the
  support. Panel 1 holds the states of the flow before step 500. Panel 2 holds the states of the
  flow from step 700 on, which the paper uses for its extrapolation test.
- **Metric.** The relative $L^2$ error of the 9 populations of a state, averaged over the
  states of a panel. The tables give the geometric mean over seeds and the other factors.

## Error on the flow after the training window

Panel 2, draw B3, 3 seeds. Each cell is the geometric mean of the error over the seeds and the
other factors.

| Problem       | `exponential` | `energy_softmax` | `raw` input | `dimensionless` input |  `mse` | `relative_l2` |
| ------------- | ------------: | ---------------: | ----------: | --------------------: | -----: | ------------: |
| Sod subsonic  |        0.0171 |           0.0080 |      0.0186 |                0.0092 | 0.0258 |        0.0067 |
| Sod transonic |        0.0092 |           0.0046 |      0.0102 |                0.0057 | 0.0129 |        0.0045 |
| Cylinder      |        0.0146 |           0.0058 |      0.0104 |                0.0085 | 0.0116 |        0.0076 |

: Main effects on panel 2, draw B3. {#tbl-closure-effects}

The best arm of every problem is `energy_softmax` with the `dimensionless` input and the
`relative_l2` loss. The arm of the paper is `exponential` with the `raw` input and `mse`.

| Problem       | Paper arm | Best arm | Ratio |
| ------------- | --------: | -------: | ----: |
| Sod subsonic  |    0.0487 |   0.0027 |    18 |
| Sod transonic |    0.0202 |   0.0013 |    16 |
| Cylinder      |    0.0187 |   0.0042 |   4.4 |

: Error on panel 2, draw B3, 3 seeds. {#tbl-closure-headline}

Trained on the flow states (draw A), the same two arms give 0.0134, 0.0032 and 0.0025 for the
paper arm and 0.0007, 0.0009 and 0.0005 for the best arm on panel 2. A closure trained on draw
A has no states outside the flow. On panel 0 (uniform over the support) the paper arm then has
an error of $4 \times 10^4$ on the subsonic tube, 1.4 on the transonic tube and 0.88 on the
cylinder. The best arm has 0.76, 0.91 and 0.25. Trained on draw B3, the paper arm has 0.029,
0.015 and 0.023 on panel 0 and the best arm has 0.017, 0.010 and 0.015.

The factors do not act independently. The table gives the error of each cell for the two
output forms at the extremes of the other two factors.

| Output           | Input           | Loss          | Sod subsonic | Sod transonic | Cylinder |
| ---------------- | --------------- | ------------- | -----------: | ------------: | -------: |
| `exponential`    | `raw`           | `mse`         |       0.0487 |        0.0202 |   0.0187 |
| `exponential`    | `raw`           | `relative_l2` |       0.0111 |        0.0080 |   0.0134 |
| `exponential`    | `dimensionless` | `mse`         |       0.0209 |        0.0115 |   0.0136 |
| `exponential`    | `dimensionless` | `relative_l2` |       0.0076 |        0.0040 |   0.0134 |
| `energy_softmax` | `raw`           | `mse`         |       0.0195 |        0.0087 |   0.0074 |
| `energy_softmax` | `raw`           | `relative_l2` |       0.0071 |        0.0050 |   0.0044 |
| `energy_softmax` | `dimensionless` | `mse`         |       0.0110 |        0.0078 |   0.0083 |
| `energy_softmax` | `dimensionless` | `relative_l2` |       0.0027 |        0.0013 |   0.0042 |

: All cells of two output forms on panel 2, draw B3, 3 seeds. {#tbl-closure-cells}

With `energy_softmax` the `dimensionless` input lowers the error of the tubes by 2.6 to 3.8
times with `relative_l2` and by 1.1 to 1.8 times with `mse`. On the cylinder it moves the error
by 5 to 12 percent: down with `relative_l2` and up with `mse`.

## Survival in the solver

The closure replaces the Levermore solve of $G$ in a run of the case, from the forecast starts
of the paper (steps 500, 2000, 2500 and 3900 for the tubes, step 500 for the cylinder). A run is
stable when it reaches the full horizon at every start with finite fields.

| Arm   | Draw | Sod subsonic | Sod transonic | Cylinder |
| ----- | ---- | -----------: | ------------: | -------: |
| Paper | A    |       0 of 3 |        0 of 3 |   0 of 3 |
| Paper | B3   |       0 of 3 |        0 of 3 |   1 of 3 |
| Best  | A    |       3 of 3 |        0 of 3 |   3 of 3 |
| Best  | B3   |       3 of 3 |        3 of 3 |   3 of 3 |

: Stable seeds. {#tbl-closure-inloop}

Only the paper arm and the best arm ran with 3 seeds. The other cells ran once. Over all the
B3 runs, every `energy_softmax` run was stable (18 of 18) and 11 of 42 runs of the other output
forms were stable. The `energy_softmax` runs include the `raw` input and the `mse` loss.

## Held-out $\gamma$

The networks train on $\gamma$ drawn uniformly from 1.2 to 1.5, with $\gamma$ as a fifth input.
Panels hold the mixture of draw B3 at fixed $\gamma$. The error is the geometric mean over 3
seeds.

| Problem       | Arm   | $\gamma = 1.35$ (inside) | $\gamma = 1.667$ | $\gamma = 2.0$ |
| ------------- | ----- | -----------------------: | ---------------: | -------------: |
| Sod transonic | Paper |                   0.0243 |           0.0753 |          0.304 |
| Sod transonic | Best  |                   0.0023 |           0.0103 |          0.034 |
| Cylinder      | Paper |                    0.048 |            0.099 |          0.216 |
| Cylinder      | Best  |                   0.0044 |            0.016 |          0.049 |

: Error against the distance from the trained range. {#tbl-closure-gamma}

The error of every arm rises with the distance from the trained range. At $\gamma = 2$ the
error of the paper arm is 8.9 times that of the best arm on the transonic tube and 4.4 times on
the cylinder. The subsonic tube has no $\gamma$ run.

The table gives the error of each output form on the same panels, averaged over the input
maps, the losses and the seeds.

| Problem       | Output                         | $\gamma = 1.35$ | $\gamma = 1.667$ | $\gamma = 2.0$ |
| ------------- | ------------------------------ | --------------: | ---------------: | -------------: |
| Sod transonic | `exponential`                  |          0.0111 |           0.0446 |          0.207 |
| Sod transonic | `density_exponential`          |          0.0098 |           0.0461 |          0.239 |
| Sod transonic | `density_weighted_exponential` |          0.0092 |           0.0381 |          0.127 |
| Sod transonic | `energy_softmax`               |          0.0046 |           0.0141 |          0.045 |
| Cylinder      | `exponential`                  |          0.0243 |           0.0690 |          0.177 |
| Cylinder      | `density_exponential`          |          0.0194 |           0.0578 |          0.169 |
| Cylinder      | `density_weighted_exponential` |          0.0165 |           0.0523 |          0.147 |
| Cylinder      | `energy_softmax`               |          0.0097 |           0.0251 |          0.067 |

: Main effect of the output form against $\gamma$. {#tbl-closure-gamma-output}

## Checks of the label

Three properties of the Levermore label on the subsonic tube (256 states, float32, CPU):

- The population sums to $2 \rho E$ to $4 \times 10^{-16}$ relative.
- $\log (G_q / w_q)$ is linear in $(1, c_{q,x}, c_{q,y})$ to $5 \times 10^{-7}$, with $c_q$ the shifted
  lattice velocities. The three multipliers fit it exactly.
- The shifted lattice breaks the symmetry at rest. At $u = 0$ the map $2 \rho E\, w_q$ differs from $G$
  by 0.064 in median relative error and 0.070 at most. A closure that starts at that output is not
  exact at rest on this lattice.

## What this does not show

- Each cell of the factorial has 3 seeds, and the in-loop test has one rollout of each seed. A
  stable run is not a run that stays accurate.
- The factors are not independent. The ratios of @tbl-closure-headline come from the best cell
  of 16, so they are a maximum over arms. The main effects of @tbl-closure-effects average over
  the other factors.
- The loss `relative_l2` improves panel 2 and leaves panel 0 unchanged. Its gain is on the flow
  states and not on the whole support.
- The three problems share the one lattice (D2Q9) and the one gas family. A network does not
  carry over to another lattice, and no run tests that.
- The Newton solve is the label and the reference. The study measures agreement with it.
