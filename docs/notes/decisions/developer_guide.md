---
kind: decision
area: docs
status: decided
opened: 2026-07-24
---

# Developer guide: verify-first acceptance, paper deviations, caveats and hygiene

**Status:** decided, recovered unchanged from `docs/tutorials/developer.qmd` of commit `ca526f82c` (2026-07-24). The body is outdated. It says `experiments/<group>/` where the cases are now `simulations/<group>/`, and `docs/issues/` where the notes are now `docs/notes/issues/`. The conventions stand as they were written.

Conventions for contributing physics and infrastructure to neurde. Command
cheat sheet and environment setup: [CLAUDE.md](https://github.com/khegazy/neurde/blob/main/CLAUDE.md). Configuration
and apps: [Quickstart](../../tutorials/quickstart.qmd), [Configuration](../../config/index.qmd).

## Verify-first feature work

Paper / analytic **verification** is the preferred acceptance bar for new
physics features. Unit tests stay for contracts; they are not a substitute
for “does this match the paper / analytic problem we claim?”

API and CLI: [Experiment verification](../../utils/verification.qmd).

1. **Pick or invent a case** that exercises the feature (existing paper
   benchmark when possible).
2. **Wire IC** in `experiments/<group>/initialize.py` and document the
   paper ↔ neurde map in the case YAML comments and/or Quarto / `docs/issues/`.
3. **Add `verify.py` (+ `reference.py` when scoring fields)** with named
   gates and a citation string **before** treating the feature as done.
4. **Land short protocols first** (`hold_analytic` / smoke steps), then the
   long spin-up that matches the literature table.
5. **pytest** covers shapes, registries, and tiny numeric invariants only —
   not Table 2 \(L^2\) or other long paper campaigns.

Ideal loop: _implementation progresses until the verify report passes (or
documented soft ceilings are met)_. Shipping without a verifier is allowed
for scaffolding, but the feature is not “accepted” until gates exist and are
run.

Do **not** put “compare to Table 2 / exact Riemann \(L^2\)” under `tests/`.
Long physics campaigns do not belong in the default pytest suite.

## Document deviations from published results

Any intentional mismatch with the reference paper or analytic setup must be
visible — not buried in a commit message:

| Where                                    | What to record                                             |
| ---------------------------------------- | ---------------------------------------------------------- |
| Case YAML header / comments              | Setup deltas (lattice, Ma, \(H/\Delta\), BCs)              |
| Quarto method page and/or `docs/issues/` | Physics stack differences, soft vs paper gates, known gaps |
| `verify` report `citation` + metrics     | What was scored and against which table                    |
| Measured tables in the issue / page      | Pass/fail with step count and device                       |

Deviations include **problem construction** (different stencil, dual-pop vs
multi-speed, adapted \(T_0\), coarser gap) as well as **final numbers**
(soft ceilings with headroom, qualitative-only grid trends). Soft neurde
gates should say they are provisional when the discrete model is not the
paper’s.

Examples already in-tree: continuum IBM Couette vs Lerogeron HRR+FV
([continuum IBM](../../lattice-boltzmann/continuum-ibm.qmd)); LODI / Li ports
of multi-speed papers on D2Q9 F+G
([thermal multispeed note](thermal_multispeed_lbm.md)).

## Runtime caveats → logs (and YAML)

Large caveats must not rely on tribal knowledge. Prefer **all** of:

1. **YAML warning comment** at the top of the case (what is / is not
   paper-faithful).
2. **`logger.warning(...)` once at initialize / first use** so simulate and
   verify runs surface the caveat in the console and job logs.
3. **Doc / issue cross-link** for the full story.

Pattern used by `experiments/lodi/initialize.py` (and similarly `li/`):

```python
logger = getattr(solver, "logger", None)
if logger is not None:
    logger.warning(
        "lodi/* Klass benchmarks run on neurde dual-pop D2Q9 F+G "
        "(adapted T0≈0.2), not the paper's single-pop D2Q17/37 thermal "
        "LBM — NRBC geometry is comparable, discrete NSF / quantitative "
        "tables are not. See docs/notes/decisions/thermal_multispeed_lbm.md."
    )
```

Case YAML companion:

```yaml
# WARNING: Dual-pop D2Q9 F+G port of a single-pop multi-speed paper case —
# NRBC geometry only; not paper-faithful discrete NSF.
```

If a verify gate is **not** claimed to match the paper table because of such
a caveat, say so in the report citation / issue measured notes rather than
quietly tightening tolerances.

## Implementation hygiene

When implementing or extending features, match existing project conventions:

- **Smallest correct change** — no drive-by refactors; update call sites,
  configs, and docs together.
- **No legacy / backwards-compat by default** — clean break unless explicitly
  requested; do not leave “removed …” comments or re-export shims.
- **Documentation** — user-facing or physics features get a Quarto page (or
  an extension of one); plans and known bugs live under `docs/issues/` until
  converted to regular docs.
- **Cite sources** in the Quarto page and/or function docstring when
  implementing from a paper or algorithm.
- **Numerical constants** — shared floors / epsilons in
  [`neurde/constants.py`](https://github.com/khegazy/neurde/blob/main/neurde/constants.py); reuse an existing named
  constant when the _role_ matches; do not invent a local `1e-12` for the
  same job. YAML / Pydantic knobs stay configurable; constants supply shared
  policy only.
- **Reuse before inventing** — search `neurde/utils/` (and nearby domain
  packages) before new helpers; no one-call-site wrappers just to name a
  one-liner. Prefer hard import updates over legacy re-export shims when
  moving symbols.
- **Tests** — targeted pytest for units/contracts; tests should not depend
  on brittle Hydra case configs that churn as the repo evolves. Paper
  acceptance → [verification](../../utils/verification.qmd), not pytest.
- **Hydra apps** — prefer `case=` / `task=` over ad-hoc scripts when an app
  exists (`simulate`, `train`, `eval`, `verify`, …).
- **Physics naming** — uppercase tensor names (`F`, `G`, `Feq`) are
  intentional; do not “fix” them to lowercase for style.
- **Dependencies** — no new packages without asking; prefer stdlib and what
  the env already provides.

## Related

- [CLAUDE.md](https://github.com/khegazy/neurde/blob/main/CLAUDE.md) — env setup, common commands, architecture map
- [Experiment verification](../../utils/verification.qmd)
- [Experiments layout](https://github.com/khegazy/neurde/blob/main/experiments/README.md)
- [Quickstart](../../tutorials/quickstart.qmd) · [Configuration](../../config/index.qmd)
