---
kind: decision
area: dugks
status: decided
opened: 2026-10-05
---

# Domain decomposition for the finite-volume solver

**Status:** decided. A DUGKS / finite-volume run is single-rank, and is refused rather
than half-supported.

## What happens today

- `validate_finite_volume_run` refuses `domain_decomposition.enabled=true` for
  `solver.type=finite_volume`.
- The simulate driver refuses `world_size > 1` for a family whose
  `supports_domain_decomposition` is false (`FiniteVolumeSolver`).
- `FiniteVolumeSolver._single_step_comm` is a no-op: the one place a halo exchange would go.

Before this was a refusal, a decomposed run built the layout (a slice per rank) and then
stepped it with no exchange, so each rank's slice saw a wall of garbage at its seams and
the run did not fail.

## What supporting it would take

The LBM path splits a compilable `_single_step` from an eager `_single_step_comm` that
exchanges the population halo with its neighbours. A finite-volume face flux needs a
different halo (the cell-centred state the face reconstruction reads, wider with the
scheme's stencil, plus the half-step `\bar f` values at the faces), and the immersed-obstacle
cells and the face geometry (`FaceAxis`) would have to speak in local indices. None of that is
started; nothing in the shipped cases needs it.

When it is wanted: the driver already builds the decomposition for every family
(`build_domain_decomposition(..., periodic=...)`); give the solver's grid reads a local extent,
implement `_single_step_comm`, set `supports_domain_decomposition = True` on
`FiniteVolumeSolver`, and delete the refusal in `validate_finite_volume_run`.
