---
kind: research
area: lbm
status: reference
opened: 2026-10-13
---

# ELBM review: ideas not (yet) in Neurde

**Source:** Hosseini, Atif, Ansumali, Karlin, _Entropic lattice Boltzmann methods: A review_, Computers & Fluids 259 (2023) 105884
(equation numbers below are the paper's). Read 2026-10-13 against `neurde/solver/lbm/stability/numeric/entropic.py`,
`neurde/nonlinear/entropy_root.py` and `docs/learned-closures/stability.qmd`. Neurde has: the entropic equilibrium
(`closure/analytic: entropic`), the isoentropic root by the series `2 - S3/(3 S2)` plus Newton, the mirror-population positivity
guard, shifted lattices (`lattice.shifts`), the product velocity sets of 1-D rules with 2 or more nodes (D2Q16 / D3Q64, and the integer-velocity D2Q49 / D3Q343),
the KBC collision and its closed-form stabilizer (idea 1), and the turbulence closures of `neurde/config/common/turbulence.py`. Everything below is absent unless said.

## What the review says about the quantity our learned stability model is trained on

- Eq. 54 defines `alpha` as the **positive root** of `H(f + alpha(feq - f)) = H(f)`. The H-theorem needs only the inequality
  `Delta H <= 0` (Eq. 68), which the convex `H` satisfies for every `alpha` between 0 and the root; the root is the _maximal_
  admissible path length (Sec. 2.6: "as any inequality accepts multiple solutions, we search for the solution corresponding to
  the maximal path length"). The root is a ceiling, not a unique target.
- Resolved flow: `alpha = 2` (BGK). Under-resolved: `alpha` is "smeared" over `[alpha_min, alpha_max]`, `1 < alpha_min < 2 < alpha_max`.
  `alpha < 2` smooths, `alpha > 2` amplifies the perturbation (Sec. 2.5). The effective turbulent viscosity is not positive
  definite: it admits backscatter, and in the cited comparison (Buzzicotti & Tauzin 2021) it agreed with DNS better than
  Smagorinsky.
- To leading order `alpha - 2 = (2 dt / 3 beta) S_ij S_ik S_jk / (S_lm S_lm)` (Eq. 62, Malaspinas et al.): a ratio of the third and
  second invariants of the strain rate, Smagorinsky-like but sign-indefinite. This is our `-S3/(3 S2)`; Eq. 59-60 give the series to
  higher order (`a_1 ... a_4`), which Neurde's first-order series does not.
- Mirror duality (Eq. 56): the mirror state's own root `alpha'` satisfies `alpha' alpha = alpha' + alpha`.

What this means for the learned model is in `stability_training_loss_gradients.md` ("alpha target").

## Ideas, in rough order of interest

1. **Entropic multiple-relaxation-time stabilizer (KBC / "Gibbs principle", Sec. 2.7, Eqs. 70-74). Built** (the single ghost group). Split `f = k + s + h`
   (conserved, stress, higher "ghost" moments). The mirror state keeps the stress at its physical `2 s_eq - s` and relaxes only
   the ghost part by `gamma`; `gamma` is chosen to maximise the post-collision entropy, with the closed form
   `gamma = 1/beta - (2 - 1/beta) <Delta s | Delta h> / <Delta h | Delta h>` (entropic scalar product `<X|Y> = sum X_i Y_i / feq_i`,
   Eq. 74). No root-finding, and the shear viscosity is never modified (dissipation goes to non-hydrodynamic modes). Used for
   transitional and high-Re wall flows (Dorschner et al. 2016/2017). Neurde has the `kbc` and `kbc_central` collisions
   (`neurde/solver/lbm/collisions/kbc.py`) and the closed-form `gamma` as the numeric stability model `kbc`
   (`neurde/solver/lbm/stability/numeric/kbc.py`). Open: `gamma` as an alternative thing for a
   learned model to predict (a bounded, well-conditioned scalar, unlike `alpha - 2` near equilibrium); extension to several ghost
   moment groups (Eq. 75-77, `gamma_m` from a correlation matrix) and independent rates for all modes (Wang 2020).
2. **Essentially entropic model (Sec. 2.6, Eqs. 64-69; Atif et al. 2017, 2022).** Solve the inequality `Delta H <= 0` for the maximal
   `alpha` analytically: bound `log(1 + x)` from convexity (trapezoid / midpoint), neglect negative-definite entropy-production
   terms, take the positive root of a quadratic, `alpha = 2c / (b + sqrt(b^2 - 4ac))` (Eq. 69). No iteration, no host sync, reduces
   to 2 near equilibrium. The low-order bounds are diffusive; the paper says higher Gauss-Legendre / Newton-Cotes bounds are
   needed. Candidates: (a) a non-iterative numeric stability model next to `entropic` (we measured Newton `iter_max` 50 holding a
   whole grid in the Mach 2 cylinder, `docs/learned-closures/stability.qmd`); (b) a cheap _ceiling_ for a learned `alpha`.
3. **Series to higher order in the entropic root (Eq. 59-60).** Our series is `2 - S3/(3 S2)`; the next terms
   (`4 a_2^2 / a_1^2 ...`, `a_n = (-1)^(n-1) / (n (n+1)) sum (f - feq)^(n+1) / f^n`) enlarge the region where Newton is not needed
   (`s2_series_max`). Also the `a_n` are cancellation-free statistics of the departure from equilibrium, a physics-motivated
   input feature set for any learned model.
4. **LES-style baselines for judging a stability model.** LBGK with a local viscosity set from Eq. 62, and Smagorinsky, were the
   controls in the entropic-as-SGS comparisons (Sec. 2.5, Buzzicotti & Tauzin 2021). Neurde has the Smagorinsky control: the turbulence closures
   `smagorinsky`, `wale`, `vreman`, `sigma` and the local `dynamic_gradient_smagorinsky` (`neurde/solver/lbm/subgrid/turbulence`)
   fold an eddy viscosity into the relaxation time, so they are the baselines to run a stability model against. Its
   `pressure_sensor`, `ducros_sensor` and `entropy_limiter` are sensors; no stability model sets a strain-based `alpha`
   from the third and second invariants (Eq. 62), which is the sign-indefinite one. See also
   `hit_inertial_range_campaign.md` (inertial-range statistics are the evaluation that paper used).
5. **Linear (von Neumann) stability map as an evaluation of a stability model (Sec. 2.3.3, Figs. 5-7).** Linearise the collide-stream
   step about a uniform flow, scan `(Ma, nu, k)`, report the largest stable Mach number. The paper uses it as "a tool to objectively
   evaluate the stabilization properties of different collision models". A learned `alpha(F)` can be put through it (it is a
   function of the local populations), which would show whether it keeps the entropic equilibrium's unconditional linear stability.
6. **Mirror-state parametrisation (Eqs. 55-56).** `alpha' alpha = alpha' + alpha` relates the forward and backward path lengths;
   a model could predict one and derive the other, or be trained with the duality as a consistency constraint. Speculative.
7. **Lattices (Sec. 4.2-4.3, Table 1).** 1-D Maxwell lattices `Q = 5, 7, 9, 11` with integer velocities and their reference
   temperatures (matching conditions, e.g. `T0 = 0.697953` for `{0, +-1, +-2, +-3}`), products to D2Q49 / D3Q343, and the shifted
   D2Q49 used for the Busemann biplane at Ma 1.5-2. Built: `velocity_set` (`neurde/lattice/velocity_set.py`) makes the products of the
   integer rules, D2Q49 and D3Q343 at `T0 = 0.697953` among them; the shifted D2Q49 Busemann case is not among the shipped
   cases (not re-checked). See `docs/notes/decisions/lattice_optimal_derivation.md` for the grid derivation.
8. **Entropic equilibria without the weights; entropic Grad-moment methods (Sec. 4.1, Eqs. 112-113, refs 56-57).** The general
   constrained-minimisation form `feq_i = rho w_i exp[sum_m lambda_m d Pi_m / d f_i]`, and equilibria constrained only by the
   collision invariants. Relevant to the Grad equilibrium. The `levermore` and `levermore_isothermal` closures
   (`neurde/closures/analytic/`) solve the constrained minimisation with moment constraints; the entropic
   Grad-moment methods (refs 56-57) are not built (not re-checked).
9. **Non-ideal fluids (Sec. 3).** Entropic free-pressure and free-energy-forcing physics for van der Waals / Korteweg fluids, with
   the entropic MRT collision. Out of scope for the current aims; recorded because it is the main other use of the construction.
