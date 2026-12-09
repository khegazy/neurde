---
kind: plan
area: data
status: deferred
opened: 2026-08-14
---

# Coarse-graining: rectangular / 3D grids and temporal `auto`

**Status:** deferred. The Dask CG operators are already axis-wise; the Hydra
and `data_tier` convenience path still assume a 2D square tier. Fine for current LBM HIT / TGV / cylinder work. Revisit
before rectangular or 3D tiers.

## TL;DR

`targets_spatial` is a list and box / spectral cutoff coarsen **per axis**.
The product API does not: `data_tier=N` expands to `[N, N]`,
`temporal_factor: auto` copies the **last** spatial ratio, and the
discretization rewrite records one spatial factor, so a rollout in physical units
(`resolution != 1`) refuses unequal factors.

## What exists today

| Surface                            | Behavior                                                                                                                                                                                                                                                                    |
| ---------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `task.targets_spatial=[nx, ny, …]` | Per-axis output size; factor must divide the fine size                                                                                                                                                                                                                      |
| Flat output tag                    | `_coarse-128-64` (full list)                                                                                                                                                                                                                                                |
| `tier_label`                       | Square 2D → compact `64`; else `64-32` or `64-64-64`                                                                                                                                                                                                                        |
| `data_tier=N`                      | `spatial_resolution_for_tier` → `[N, N]` (always 2D, also for a non-square 2D grid such as `500x300`)                                                                                                                                                                       |
| `temporal_factor: auto`            | `round(n_{X[-1]} / target_{X[-1]})` (LBM CFL habit)                                                                                                                                                                                                                         |
| Remainder time / space             | Dropped (`trim_excess`, time windows that do not fill a factor)                                                                                                                                                                                                             |
| Discretization attrs               | `grid` updated; `resolution = 1`: `length = grid`; otherwise `resolution` is multiplied by the factor (`length = grid * resolution` keeps the physical extent), `ValueError` on unequal spatial factors; the temporal `resolution` scales by `temporal_factor` the same way |

Unequal spatial factors (`512×256 → [128, 128]` → factors `(4, 2)`) are
**allowed** by the kernel, and by the discretization rewrite when `resolution = 1`
(`update_output_discretization_attr` raises `ValueError` for them otherwise). Time
then follows Y only (`256/128 = 2`).

## Future work

- Stop expanding an integer `data_tier` to 2D square. Accept a list or a
  `tier_label` string (`64-32`, `64-64-64`).
- Derive `temporal_factor: auto` from the spatial factors (require they match,
  or use `max(factors)`), or drop `auto` on anisotropic cases.
- Decide whether mixed box factors are valid physics or an error for lattice-unit
  rollouts (they are an error for physical units: one spatial `resolution` cannot
  record two factors). Spectral cutoff already means “restrict to this Nyquist per
  axis.”

## Related code

- Operators: `neurde/data/coarse_graining/ops/box.py`
- Tier naming: `tier_label` in `neurde/runtime/dataset/layout.py`
- Square expansion: `spatial_resolution_for_tier` in
  `neurde/runtime/dataset/resolve.py` (used by
  `apply_data_tier_to_task_datasets`)
- Time `auto`: `build_dataset_plan` in `neurde/data/coarse_graining/classify.py`
- Attr rewrite: `update_output_discretization_attr` in `neurde/data/coarse_graining/metadata.py`
