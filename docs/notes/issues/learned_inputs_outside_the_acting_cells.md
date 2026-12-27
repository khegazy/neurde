---
kind: issue
area: lbm
status: open
opened: 2026-12-26
---

# What a collision reads in the cells that do not act is not settled

**Status:** open (2026-12-26). The maintainer left it as an issue, to be revisited. The build
of [collision_forward_in_base.md](../plans/collision_forward_in_base.md) changes nothing
described here except Corbetta, as the maintainer decided.

## Summary

Three collisions replace what they read outside the acting cells by zero before they compute.
A fourth, Corbetta, loses that protection in the build named above. Whether the three zeros
should also go, and what Corbetta should do with a solid cell that holds `nan`, is open.

The acting cells are the cells inside the filter, inside the run mask `fluid_mask`, and that
the method can compute. Line numbers are those of `main` at `63379bd`. Paths without a prefix
are under `neurde/solver/lbm/collisions/`.

## The three zeros

| Where                                            | What is set to zero outside the acting cells |
| ------------------------------------------------ | -------------------------------------------- |
| `entropic/learned/mlp.py:112-113`                | the features of the entropic MLP             |
| `kbc/learned/mlp.py:105-106`                     | the features of the KBC MLP                  |
| `entropic/numeric/entropy_limiter.py:241-245`    | the nonequilibrium entropy of the limiter    |

Pull request 7 (`faf737e`) added them. Each computes every cell and keeps the values of the
acting cells with `torch.where`. Two tests state what the zeros are for:

- `test_a_nan_in_a_solid_cell_reaches_no_fluid_value_and_no_gradient`
  (`tests/solver/lbm/collisions/entropic/learned/test_mlp.py:311`).
- `test_a_solid_cell_at_equilibrium_gives_no_nan_gradient_to_the_smooth_limiter`
  (`tests/solver/lbm/collisions/common/test_acting_cells.py:510`). The comment in the limiter
  says that a solid cell at equilibrium has an entropy of 0, where the gradient of the smooth
  limit is not finite for an exponent below 1.

After the build, the three zeros are written as the `outside` argument of
`BaseCollision.gather_acting`, with the same numbers.

## What the maintainer said

- On Corbetta ([collision_gather_route.md](../plans/collision_gather_route.md), answer 8):
  "The behavior of setting values equal to 0 totally defeats the purpose of the gather and
  scatter, which is meant to reduce the number of evaluations. Remove this zero-setting
  functionality."
- On whether that answer reaches the two MLPs and the limiter (2026-12-26): "leave this as an
  issue. I'm not sure if the limiter case is for DUGKs or not. This will be revisited."

## What is open

1. **Do the three zeros go too?** If they do, the `outside` argument of `gather_acting` goes
   with them, and the two tests above stop holding.
2. **Is the limiter's case one of DUGKS?** The maintainer is not sure. Nobody has checked
   which solver the limiter's zero was written for.
3. **Corbetta and a solid cell that holds `nan`.** Today Corbetta gathers, so its network
   never reads a solid cell. After the build its network reads every cell, with no zero input
   and no guard. The gather-route plan reasons that a `nan` in a solid cell would then reach
   the weights in the backward pass, because the product `0 * nan` is `nan`. No test covers
   it, and it was not measured. Whether any shipped case holds `nan` in a solid cell was not
   checked either.

## What would settle it

- A run of each of the three collisions with its zero removed, on a case with obstacles, that
  reads the gradients of the weights.
- The same for Corbetta after the build.
- A search of the cases and the solvers for where a solid cell can hold `nan`, and for which
  solver the limiter runs in.

## Confidence

- **Sure:** where the three zeros are, and what the two tests assert. Both were read on
  `63379bd`.
- **Not measured:** every statement above about gradients. They are the reasoning of the two
  plans and of the code comments.
