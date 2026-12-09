---
kind: research
area: training
status: measured
opened: 2026-11-23
---

# The Sod instability: the total variation term fixes it, and its default weight did nothing

**Question.** Trained in this repository, learned closure on `sod/subsonic` goes non-finite a few hundred
steps into a forecast. The paper shows 499 smooth steps. What is missing?

**Answer.** The second stage needs the total variation term (TVD) at a weight far above the
recipe's 0.1. At 1e8 and 1e9 every forecast we ran stayed finite to 1000 steps and smooth.
Without the term, most did not. Nothing else we changed moved the failure step by more than the
scatter between seeds.

The scratch scripts of these runs sat on a private GPU machine and are not in the repository.
The numbers below are what they measured.

## Setup

- **Stage 2.** The closure of G inside the solver: bf16 autocast over fp64 physics, 47 500
  optimizer steps, a fixed window of 25 steps with dense BPTT, constant learning rate 5e-5, gradient
  clip 1.0, relative L2 on Geq, a 4 x 64 ReLU network.
- **Data and solver.** `sod/subsonic` at right density 1.8, 5000 steps, train split 10%. The
  piecewise stabilizer has the top tier at `2 tau` (commit `967ac57bc`).
- **Starts.** The stage-1 models of seeds 0 and 1, each trained 45 000 steps with the authors'
  recipe.
- **Forecast.** From step 500 for 1000 steps, in fp64, at every saved checkpoint (six per run).
- **The term.** `total_variation_diminishing` on density, velocity and temperature, with
  `monitor_only=false` and the scale W below.

## Result

Checkpoints finite to 1000 steps, out of 12 (6 for each of the 2 starts):

| W       | Finite | Density L1 at +499 (median) | Temperature L1 at +499 (median) |
| ------- | ------ | --------------------------- | ------------------------------- |
| no term | 4      | 3.4e-3 (the 4 survivors)    | 1.4%                            |
| 1e7     | 5      | not compared                | not compared                    |
| 1e8     | 12     | 3.2e-3                      | 0.68%                           |
| 1e9     | 12     | 3.2e-3                      | 0.93%                           |
| 1e10    | 12     | 6.8e-3                      | 2.0%                            |

- **Without the term.** The seed 0 start gave 168, 755 and then four runs finite to 1000. The seed 1 start failed at 149 to
  210 in all six checkpoints. A third start (seed 3) failed at 135 to 268.
- **Fan noise** (mean |d2| of density over x 1100 to 1500, reference 9e-7 at +499). With the term
  at 1e8: 1e-6 to 4e-6, with one outlier at 3e-5. The no-term checkpoints that survive: 2e-4 to 4e-4.
- **1e10 over-damps.** The errors double, and one checkpoint shows T max 0.229 and u min -0.085
  at +1000.
- **Early checkpoints.** The term already stabilizes the checkpoint at step 11 875, where the
  runs without it fail at about 150.

## What did not matter

Each was tested, and none moved the failure step beyond the seed scatter:

- the simulation and units; precision (bf16 against fp32 against fp64); gradient clipping
  (static, none, ZClip); longer training (416 000 steps in fp32);
- IPTA: it lowers the noise 25 to 100 times and does not move the failure step;
- stage-1 accuracy: a fixed exponent offset cut the one-step error 7 times with no later failure;
  scaling the inputs made it worse (failure within 10 steps);
- the stabilizer bands: all three set to the authors' as-released 1.851 gave no gain at stage 1;
- the `piecewise` top tier at `tau` instead of `2 tau`: a real defect, fixed, with no effect on
  stage 1.

## The weight is not portable

The neurde term is a mean over space. The authors' term is a sum over space, squared, with weight 15. On 3001 cells the two differ by about `N^2` times the step count: neurde's 0.1 is about
3.6e10 times smaller than their 15. A scale of 1e8 is the authors' 15 in this term's units: in the
dimensionless weights below it sits 26% under the authors' on each variable.

Dividing the rise by the reference's own total variation (sum of |dU| over x at steps from 100:
density 2.64, velocity 0.15, temperature 0.176, constant in time) turns a scale W into a
dimensionless weight `w = W * TV_ref^2`:

| W           | w, density | w, velocity | w, temperature |
| ----------- | ---------- | ----------- | -------------- |
| 1e7         | 7.7        | 0.026       | 0.034          |
| 1e8         | 77         | 0.26        | 0.34           |
| 1e9         | 770        | 2.6         | 3.4            |
| 1e10        | 7 700      | 26          | 34             |
| authors' 15 | 104        | 0.35        | 0.46           |

At w = 77 on density, a 1% rise of the total variation costs about 8e-3, as much as the data
loss. The term is a constraint there, not a regularizer. The working window is one decade wide.
A weight-free version (normalized by the reference variation, with an adaptive multiplier whose
tolerance comes from the data) is left for later.

## The cases

The authors' repository has two Sod cases:

|                      | Case 1 (`sod/subsonic`) | Case 2 (`sod/transonic`) |
| -------------------- | ----------------------- | ------------------------ |
| Left / right density | 0.5 / 2.0 in the code   | 1 / 0.125                |
| Pressure ratio       | 2.0                     | 10                       |
| Stage-2 TVD          | none                    | weight 15                |

Exact Riemann solution, gamma 2, `c = sqrt(gamma T)`:

| Right density         | Pressure ratio | Shock Mach | Flow Mach behind the shock |
| --------------------- | -------------- | ---------- | -------------------------- |
| 1.8 (this repository) | 2.22           | 1.26       | 0.27                       |
| 2.0 (authors' code)   | 2.00           | 1.22       | 0.23                       |
| 2.5 (paper text)      | 1.60           | 1.14       | 0.16                       |
| transonic             | 10             | 1.66       | up to 0.93                 |

"Subsonic" names the flow. The shock moves at Mach 1.14 to 1.26 in all three. The repository's 1.8
is the strongest of the three. It is an inference from the paper's Mach figure.

## Not tested

- **The right density.** There is no run without the term at 2.0 or 2.5. A weaker shock may be
  stable without it. Their stage 2 at 2.0 needed about 250 000 steps even in their solver, which
  diffuses through its streaming interpolation. The density, the solver and the training length
  vary together.
- **The transonic case.** `sod/transonic` was not run. The authors use the term there.
- **The curricula.** The pipeline's second stage trains through a growing horizon at other
  learning rates. These runs used a fixed window.
- **Seeds and precision.** Two starts, fp64 forecasts, density 1.8 and a horizon of 1000 steps.
  fp32 and densities 2.0 and 2.5 were not forecast with these models.
- **Which variable matters.** The ablation of density alone against velocity and temperature
  alone was not run.
- **IPTA with the term.** The term scored zero on spaced targets until commit `e0b264f0f`. It
  has not been run with IPTA on real data.
