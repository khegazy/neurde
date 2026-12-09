---
kind: research
area: training
status: measured
opened: 2026-11-04
---

# A-priori study: what the filtered 256² Re-50k run asks of α

**Question.** Before training a stability model on rollouts at 64²–128², is there a local,
non-chaotic target (the filtered subgrid stress of the fine run) that α can be fitted to, and
what do the ELBM root, a constant and Smagorinsky do against it?

**Data and method.** One doubly periodic run, Re 50k, Ma 0.1, D2Q9, 256², fp64, slots 1500–9900
every 100 (85 frames). Each frame is box-filtered by r = 2, 4, 8 (N = 128, 64, 32). Mass and
momentum of the filtered populations are exact (checked to 1e-19). The subgrid stress is the Favre
stress of the fine velocity, `tau_ij = <u_i u_j> − <u_i><u_j>`, deviatoric part. An α adds the
eddy viscosity `nu = r cs² tau_c (2−α)/α` with `tau_c − ½ = (tau_f − ½)/r`
(`nu_of_alpha`/`alpha_of_nu` round-trip to 1e-17). The ELBM root of the _filtered_ populations is
found with the same `entropy_alpha` the numeric stabilizer uses; on the fine grid it reproduces
the stored α of the next slot to 5e-8 (max). Scripts and raw numbers: a probe that is not part of the repository.

## Results

1. **Energy: the subgrid term is not a drain.** The true filtered stress transfers energy
   _back_ to the resolved scales at low k and is near zero above (`tau_ij S_ij > 0` in 85 % / 94 %
   / 94 % of frames at N = 128 / 64 / 32). Its net is −1.4e-11, −2.1e-10, −1.1e-9; molecular
   viscosity drains +2.0e-9, +1.8e-9, +1.5e-9. At N = 32 the subgrid term cancels the molecular
   drain. Reproducing it needs `alpha > 2` (negative added viscosity), which is inside the entropic
   family but must stay above the stability limit `nu_mol + nu_t ≥ 0`. A constant fitted to the energy budget comes out
   `nu / nu_mol = −0.01, −0.15, −1.08` (negative at N = 32). This is the 2-D inverse cascade, and it is consistent with the
   `nu_eff < 0` cells of the ladder in `stability_training_loss_gradients.md`.
2. **Enstrophy: forward, and several times molecular.** The true enstrophy transfer is positive
   and concentrated at the highest k. A constant `nu` that matches it is `0.47, 1.8, 2.0 × nu_mol`
   (N = 128, 64, 32); Smagorinsky matches it with `C = 0.069, 0.074, 0.048`, not 0.17. At C = 0.17
   it drains 2–26× the molecular energy drain and 7.5–8× the true enstrophy drain
   (`spectral_drain.png`).
3. **The ELBM root adds almost nothing.** Its added viscosity is `0.003, 0.02, 0.14 × nu_mol`;
   `|α − 2|` at the 99th percentile is 2e-4, 3e-4, 9e-4. Its enstrophy drain is 0.06× (N = 128) and 0.12× (N = 64) of the
   true one, and the wrong sign at N = 32 (`budget_ratio` in that probe), and its spatial pattern does not correlate with the
   true transfer (`corr_theta` 0.24, 0.05, −0.10). So at 32²–128² the Newton root is not close
   to the right α, which is the premise of the model, now measured.
4. **What the local enstrophy transfer can be predicted from** (held-out time blocks, scalar `nu(x)`
   from a 64×64 MLP trained on the transfer density θ itself; test R² of θ, 4×4-block-mean R²):

   | features                             | N=128         | N=64          | N=32          |
   | ------------------------------------ | ------------- | ------------- | ------------- |
   | strain only                          | −0.47 / −0.74 | −0.14 / −0.21 | −0.03 / −0.16 |
   | strain + ELBM root deviation         | −0.40 / −0.53 | −0.45 / −0.79 | −0.01 / −0.14 |
   | strain + departure moments           | 0.01 / 0.05   | −0.26 / −0.25 | −0.04 / −0.18 |
   | local macro (strain, ∇ω, ω, ρ, ∇·u)  | 0.10 / 0.22   | −0.11 / 0.03  | −0.02 / −0.02 |
   | macro + departure                    | 0.18 / 0.30   | 0.03 / 0.16   | 0.05 / 0.10   |
   | macro + departure + 3×3 stencil of u | 0.28 / 0.39   | 0.09 / 0.28   | 0.15 / 0.20   |

   Constant `nu` and Smagorinsky score between −0.09 and 0.05. Nothing local predicts more than
   about a quarter of the variance, and the useful gain comes from neighbouring-cell information.
   The departure moments and the ELBM root add nothing beyond the macroscopic state.

## Reading

- The target a closure must hit is a forward enstrophy transfer with a small, partly
  backscattering energy transfer. α > 2 can carry the backscatter but only down to the stability
  limit, so the model has to be allowed α > 2 and a loss that rewards energy conservation alone
  would push it the wrong way.
- Enstrophy is the budget to match, and the constant that matches it is a first baseline that
  every learned model must beat; Smagorinsky `C ≈ 0.05–0.07` is a second.
- Pointwise prediction of θ is poor for every pointwise feature set, so a pointwise loss on
  filtered quantities is not a good target. A budget (per-shell or block-mean) target is
  better posed, which is also what the spectral term does.
- Neighbourhood information is what helps, which argues for a model that sees a stencil, not a
  pointwise MLP of the departure moments.

## Limits

One initial condition and one Re; 2-D; box filter (the file's own N = 256 is the "truth", itself
near but not at DNS). The filter is not the one the draft paper trains against, and the θ-fit
used a single small MLP and 150 epochs per fold. The R² values are low enough that a better
fit might move them, but the budget numbers (1–3) do not depend on a fit. A second Re
(62.5k, 75k, in the earlier ladder data) and a cell-centred versus box filter are the obvious
checks.

## Does a DEQ earn its place? (2026-11-04)

Same data, target and loss as item 4 (enstrophy-transfer MSE, scalar `nu(x)`), hidden width 24,
1500 steps, 5 held-out time blocks × 2 seeds (in that probe). Models: `mlp1` pointwise MLP;
`ff3` three 3×3 convs; `rnn3` the DEQ cell (`z ← gelu(conv3(z) + inj(x))`) unrolled 6 steps with
plain backprop; `deq3` the same cell solved to a fixed point with torchdeq (Anderson, implicit
gradient); `deq1` a pointwise DEQ (1×1 convs). Mean over the 10 fits; `corr` is the correlation
of the modelled and true θ.

|      | N=128 R²(θ, 4×4) / corr | N=64        | N=32         |
| ---- | ----------------------- | ----------- | ------------ |
| mlp1 | 0.16 / 0.46             | 0.16 / 0.33 | 0.05 / 0.22  |
| ff3  | 0.43 / 0.66             | 0.40 / 0.55 | −0.01 / 0.51 |
| rnn3 | 0.45 / 0.66             | 0.19 / 0.63 | 0.33 / 0.61  |
| deq3 | 0.27 / 0.58             | 0.22 / 0.38 | −0.15 / 0.28 |
| deq1 | 0.24 / 0.48             | 0.20 / 0.32 | −0.01 / 0.18 |

- Spatial coupling is the gain (`ff3`, `rnn3` over `mlp1`: +0.27 / +0.20 in corr at N = 128).
  Iteration without coupling (`deq1` vs `mlp1`) adds nothing beyond noise (corr +0.01, −0.01, −0.04).
- The equilibrium solve does not help: `ff3` beats `deq3` in all 10 paired fits at N = 128 on both
  scores, and `rnn3` (same cell, no solve) is at least as good as `deq3` everywhere in corr.
- The solve is also the unreliable part: the torchdeq residual is 0.02 / 0.17 / 0.51 (N = 128 / 64 /
  32; tolerance 1e-3, so it does not converge), the largest gradient norms are 5–10× those of the
  feed-forward models (up to 139 vs 23 at N = 128), and a fit takes 135 s against 3–6 s.
- N = 32 is poor for every model with a pointwise budget (`budget_ratio` far from 1); only `rnn3`
  holds. R² has a spread of ±0.2 across folds, so only the paired comparisons above are claims.

Limits: one run, one Re, the same data as the rest of this note; the DEQ cell is generic, not the
paper's entropy-root hints (item 3 says those carry no signal beyond the macro state); one width
and step count, no tuning of the solver or of a Jacobian penalty.

## Structural limits of a scalar α (2026-11-04)

Probes that are not part of the repository; frames 1500–9900 every 200 (400 for the variance share).

- **Stress alignment.** For a deviatoric stress `tau` and strain `S`, the best scalar viscosity at a
  point is `nu* = −tau:S / (2 S:S)` and it carries `(tau:S)² / (S:S)` of `|tau|²`. Summed over the
  domain that is 0.4 %, 1.3 % and 1.5 % of the stress variance at N = 128 / 64 / 32 (the pointwise
  mean of the cosine² is 0.08–0.11). A scalar α is a very narrow closure of the stress. Matching
  the _enstrophy transfer_, which is what the trained models above did, is a different and
  better-posed target, so `nu*` is not an upper bound for it.
- **The entropy ceiling.** The viscosity the energy transfer asks for, from 4×4-block sums, needs
  `alpha > root` (the H-theorem ceiling) in 66 %, 73 % and 80 % of the busier-than-median blocks and
  `alpha > 2` in 55 %, 60 % and 70 %. In 0 %, 7 % and 31 % of them the total viscosity
  `nu_mol + nu*` would be negative. The median `|alpha_req − 2|` is 1.2e-5, 1.2e-4, 4.6e-4 against
  6e-6, 1.3e-5, 6e-5 for the root's. So the stress-matching α wants backscatter that the ceiling
  forbids; the reachable part of the closure is the forward (dissipative) part, below the root.
- Block `nu*` is a noisy energy-optimal estimate; this is a bound on what a scalar can reach, not
  a fit of one.
