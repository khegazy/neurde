---
kind: plan
area: lbm
status: proposed
opened: 2026-12-26
---

# A collision config chooses whether a collision gathers its acting cells

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development
> (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Status:** proposed design, fourth revision (2026-12-26), written for the maintainer to
review. Nothing is built. The first revision deleted the gather; the maintainer reversed that.
The third and fourth revisions hold the maintainer's answers on the name, Newton's statistics
and Corbetta ([Decided](#decided)). One question is open ([Open questions](#open-questions)).

**Goal:** Every collision that accepts a filter can evaluate in two ways, and one config field,
`evaluate_on_filtered`, chooses between them. Route 1 computes every cell and applies the filter
after the evaluation. Route 2 gathers the acting cells, computes them alone and scatters the
result back. The choice lives in one place and is acted on in one place.

**Architecture:** `BaseCollision.gather_acting` and `BaseCollision.scatter_acting` stay the
only code that knows the route. Each reads `self.config.evaluate_on_filtered`. Every method calls the
pair on every tensor it reads and writes, so no method branches on the route. The class flag
`gathers_acting`, the entropic MLP's instance override of it, and the three `torch.where`
calls that methods wrote around the pair are removed.

**Tech stack:** Python, PyTorch (Dynamo for the compile tests), pydantic configs, Hydra
presets, pytest.

**Code level:** research-grade (kept and shared code). The code blocks are signatures and
short pseudocode, not bodies.

**Starts from:** the branch `normalization_schemes` at `750c956`, merged into `main`. The
build begins after that merge. **Line numbers** are those of `750c956` and must be re-read
after the merge. Paths without a prefix are under `neurde/solver/lbm/collisions/`.

## Global constraints

- **One route switch.** `config.evaluate_on_filtered` is the only name that selects the route. No
  class attribute, instance attribute or method body repeats it.
- **One gather and one scatter.** No method calls `torch.where(cells, ...)`, boolean
  indexing, `index_put` or `nonzero` on the acting cells. It calls `gather_acting` and
  `scatter_acting`.
- **The defaults keep the code compiled.** `evaluate_on_filtered` is `False` on every config except
  that of a method that runs outside the compiler. On `750c956` that is Newton only.
- **The numbers of the branch stay** in each collision at its new default, with the two
  exceptions of [What changes on purpose](#what-changes-on-purpose).
- **Notes and git.** Run `python scripts/notes_index.py` after this note moves onto the build
  branch. Push the build branch under its own name. GPU jobs are charged to `m4790`.

## Summary

- **What the maintainer read as duplication.** The branch has one gather and one scatter, but
  the choice of route is spread over three places. They are a class flag (`gathers_acting`,
  set on five classes), an instance override in the entropic MLP (`self.gathers_acting =
  self.filter is not None`), and a `torch.where` written by hand in the two MLPs and the
  entropy limiter. A method that is switched to the other route today needs its body edited.
- **What the plan does.**
  1. It adds `evaluate_on_filtered: bool = False` to `CollisionConfigBase`. Newton's config sets it to
     `True`, because Newton's `entropic_scale` runs under `@torch.compiler.disable`.
  2. `gather_acting` and `scatter_acting` read the field, and the class flag is deleted.
  3. `gather_acting` gains an `outside` argument, which mirrors that of `scatter_acting`: in
     route 1, it is what the cells outside the acting cells read. A learned method passes `0.0`,
     which replaces the hand-written `torch.where` lines.
  4. Every method that accepts a filter is made correct in both routes. Two are not today: the
     KBC MLP never gathers its features, and the entropy limiter's `torch.where` has the shape of
     route 1 only.
  5. A refusal: a config with `evaluate_on_filtered: true` on a class that refuses a filter is refused
     at compose time, beside the filter check.
  6. Newton's statistics count the acting cells only, in both routes. So the solid cells and the
     cells outside the filter never enter them.
  7. Corbetta never gathers. Its `__init__` refuses `evaluate_on_filtered: true`, and its
     network reads the populations of every cell as they are.
- **The defaults change two collisions.** The filtered entropic MLP and Corbetta gather today
  and compute every cell after the change. Their outputs then agree with the branch to
  roundoff.

## Decided

1. **The gather and scatter stay, as a second route.** The maintainer, after the first
   revision: "I would like to keep the gather and scatter capability, but have two routes to
   evaluate the model. Route 1) runs the old approach where the filter is only used after the
   neural network evaluation. Route 2) The current gather and scatter approach."
2. **A collision config field chooses the route,** and it is `False` by default, "unless it
   makes sense to use them for collision methods that do not compile."
3. **The method class and the type base apply the filter.** The type base sets the value of the
   cells that do not act; the method passes it to `scatter_acting`.
4. **The plan starts from the code of `normalization_schemes`,** after it is merged.

The maintainer's answers to the second revision.

5. **The config field is named `evaluate_on_filtered`.** `True` is route 2. The methods
   `gather_acting` and `scatter_acting` keep their names.
6. **Newton's statistics exclude the cells that do not act in both routes.** The maintainer:
   "Fix the newton statistics, whether it is runs with or without gather/scatter it should
   still exclude the objects and work as expected."
7. **Corbetta does not gather by default.** The maintainer: "Corbetta should not use the gather
   and scatter by default." Its config keeps `evaluate_on_filtered: false`.
8. **Corbetta reads no zeros, and never gathers.** The maintainer: "The behavior of setting
   values equal to 0 totally defeats the purpose of the gather and scatter, which is meant to
   reduce the number of evaluations. Remove this zero-setting functionality. You can make a
   check in the init function to make sure the gather/scatter boolean is always False."
   `Corbetta.__init__` raises a `ValueError` when `config.evaluate_on_filtered` is `True`.

## Terms

- **Filter.** A registered class (`filters/`) that selects, from the carrier, the cells where a
  collision computes what departs from BGK.
- **Run mask.** `fluid_mask` on `fields.obstacles`: true in the fluid cells of a case with
  obstacles.
- **Acting cells.** The cells inside the filter, inside the run mask, and that the method can
  compute (`method_filter`). `BaseCollision.acting_cells` returns a boolean tensor of shape
  `(batch, 1, *grid)`, or `None` when every cell acts.
- **Outside value.** What a cell that does not act takes. The type sets it: `alpha = 2` for the
  entropic type, the bounded closed-form `gamma` for KBC, and the BGK collide for MRT and
  Corbetta.
- **Route 1 (every cell).** The method computes every cell; `scatter_acting` keeps the acting
  cells and puts the outside value in the others.
- **Route 2 (gathered).** `gather_acting` copies the acting cells into a tensor of shape
  `(1, C, n, 1, ...)`, with `n` the number of acting cells; the method computes them alone;
  `scatter_acting` puts them back and fills the others.
- **Graph break.** A point where Dynamo splits the compiled step into two graphs with eager code
  between them. Route 2 gives one when it is compiled, because `n` is known only at run time.

## What exists on the branch

| Class                         | File (at `750c956`)                                   | Route today                  | Works in the other route?                          |
| ----------------------------- | ----------------------------------------------------- | ---------------------------- | -------------------------------------------------- |
| `BaseCollision`               | `common/base_collision.py:113, 469-534`               | flag `gathers_acting = True` | -                                                  |
| `EntropicNewtonRaphson`       | `entropic/numeric/newton.py:129-181`                  | 2                            | Yes, except `failed` (line 159-163)                |
| `MLP` (entropic)              | `entropic/learned/mlp.py:95, 110-122`                 | 2 with a filter, else 1      | Yes; branches on the flag itself                   |
| `Corbetta`                    | `learned/corbetta.py:270-285`                         | 2                            | Yes                                                |
| `MRT`                         | `mrt/mrt.py:89, 216-251`                              | 1 (flag on the class)        | Yes                                                |
| `EntropicPiecewise`           | `entropic/numeric/piecewise.py:56, 149-189`           | 1 (flag on the class)        | Yes                                                |
| `EntropicEntropyLimiter`      | `entropic/numeric/entropy_limiter.py:82, 166-255`     | 1 (flag on the class)        | No: `torch.where(cells, entropy, 0.0)` at 241-245  |
| `KBCClosedForm`               | `kbc/kbc.py:187`, `kbc/numeric/closed_form.py:83-94`  | 1 (flag on `KBC`)            | Yes                                                |
| `MLP` (KBC)                   | `kbc/learned/mlp.py:104-113`                          | 1 (flag on `KBC`)            | No: it never gathers its features                  |

Three facts shape the design.

1. **Newton runs outside the compiler.** `entropic_scale` is marked `@torch.compiler.disable`
   (`newton.py:107`). Its gather costs no graph break and saves the solve of the cells that do
   not act. So route 2 is its right default.
2. **No other method that accepts a filter runs outside the compiler.** The three DEQ methods
   that do (`entropy_root_deq.py:357`, `native_deq.py:305`, `paper_entropy_root_deq.py:418`)
   refuse a filter, so the field does not apply to them.
3. **The checkpoint interface ignores the filter** (`INTERFACE_EXEMPT`, config
   `base_collision.py:44`). The route does not change the function of the weights either, so
   the new field joins the exemption.

## The design

### The config field

```python
# neurde/config/collisions/common/base_collision.py, beside `filter` (line 60)
evaluate_on_filtered: bool = False
"""
Whether the collision computes its acting cells alone (route 2) or every cell (route 1).

Route 2 does less work under a filter that keeps few cells, but the number of acting
cells is known only at run time, so a compiled step splits there. A method that runs
outside the compiler defaults to True. A class that refuses a filter refuses True.
"""
INTERFACE_EXEMPT = frozenset({"filter", "evaluate_on_filtered"})

# neurde/config/collisions/entropic/numeric/newton.py
evaluate_on_filtered: bool = True  # entropic_scale runs under torch.compiler.disable
```

### `BaseCollision` holds the one switch

```python
# common/base_collision.py. Deleted: the class flag gathers_acting (line 113).
def gather_acting(
    self, field: Tensor, cells: Tensor | None, outside: float | None = None
) -> Tensor:
    """Give the method what it computes on: the acting cells alone, or every cell."""
    # cells None, or the class refuses a filter: field.
    # Route 2 (config.evaluate_on_filtered): today's gather (lines 489-497).
    # Route 1: field, or torch.where(cells, field, outside) when outside is given, after
    # the same padding on the right that route 2 applies.


def scatter_acting(
    self, values: Tensor, cells: Tensor | None, outside: Tensor | float
) -> Tensor:
    """Put the outside value in the cells that do not act. Unchanged, but reads the config."""
```

- **Why `outside` on the gather.** In route 1, a learned method must not read a solid cell,
  which may hold `nan`: `torch.where` passes no gradient to the branch it does not take, but a
  `nan` there still gives `0 * nan = nan` in the backward of some operations. Both MLPs and the
  limiter set those cells to zero by hand today. With the argument, they write
  `self.gather_acting(features, cells, 0.0)`, which is correct in both routes. In route 2 the
  argument has no effect, because the gathered tensor holds only acting cells.
- **The cells of the feature normalization.** A learned method hands the cells that count to
  `feature_normalize(..., cells=...)`. In route 2 those are every gathered cell. The method
  writes `cells=self.gather_acting(cells, cells)`: route 1 returns `cells`, and route 2 returns
  an all-true mask of the gathered shape. The method needs no branch on the route.
- **The refusal.** `check_filter` (`base_collision.py`, called by the constructor and the
  compose check) also raises when `config.evaluate_on_filtered` is `True` and the class does not accept
  a filter. The message names the field and the classes that accept a filter.

### What each method writes

| Method           | Change                                                                                                                                                                                                                 |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Newton           | `failed = self.gather_acting(~self.method_filter(fields), cells)` replaces the branch at 159-163. In route 2 it is all false, because the acting cells exclude the failed ones; in route 1 it is today's dense value. The statistics take `counted` ([below](#newtons-statistics-count-the-acting-cells-in-both-routes)). |
| Entropic MLP     | Line 95 and its comment go. Body: `features = self.gather_acting(self.build_features(fields), cells, 0.0)`, `feature_normalize(features, cells=self.gather_acting(cells, cells))`, `run_per_cell`, `scatter_acting`.     |
| KBC MLP          | The same body as the entropic MLP, with its own outside value (`bounded_gamma`). This adds the gather it lacks.                                                                                                         |
| Corbetta         | `__init__` raises a `ValueError` when `config.evaluate_on_filtered` is `True`, naming the field. The network reads `F` of every cell, with no gather and no zero input. `scatter_acting(collided, cells, bgk)` is unchanged. |
| Entropy limiter  | `nonequilibrium_entropy(fields)` computes every cell and loses its `cells` argument. `entropic_scale` writes `entropy = self.gather_acting(self.nonequilibrium_entropy(fields), cells, 0.0)` in place of the `torch.where`. |
| MRT, piecewise, closed form | Lose only their class flag.                                                                                                                                                                                |
| `KBC`            | Loses its class flag.                                                                                                                                                                                                 |

- **Corbetta's network now reads the solid cells.** On the branch Corbetta gathers, so it
  never reads one. Corbetta divides by `clamp_floor` of the sum of the populations
  (`corbetta.py:163`), so a zero cell is finite. A cell that holds `nan` is not: its value is
  discarded by `scatter_acting`, but in the backward pass `0 * nan = nan` reaches the weights
  through the activations. Answer 8 accepts this; the plan adds no guard and no test of it.
- **Corbetta's refusal is in `__init__`, as answer 8 says.** It therefore fires when the
  collision is built, not at compose time. Overriding `check_filter` on `Corbetta` would refuse
  the config before any job starts, because the compose check calls it too.
### Newton's statistics count the acting cells in both routes

In route 2 the solve holds only the acting cells, so its statistics already leave out the solid
cells and the cells outside the filter. In route 1 the solve holds every cell. Without a mask,
the solid cells and the cells outside the filter would enter every mean and maximum. A solid
cell may not converge at all, so it could set `iter_max` and `hit_max_iter_frac` alone. The two
reductions take a mask of the cells that count.

```python
# neurde/simulation/statistics.py:30
def iter_stats_on_device(
    steps_used: Tensor, *, max_steps: int, cells: Tensor | None = None
) -> Tensor:
    # cells None: as today. Otherwise the histogram, the mean and the max count only the
    # cells where *cells* is true: bincount with the mask as weights, a mean whose
    # denominator is cells.sum().clamp_min(1), and the max of torch.where(cells, steps, 0).
    # An empty mask gives zeros with no host read, so a compiled caller keeps one graph.

# entropic/numeric/newton.py:235
def step_stats(
    self, root: EntropyAlpha, failed: Tensor, cells: Tensor | None = None
) -> Tensor:
    # Each of the eight values is taken over *cells* when given: passes (the most
    # iterations), the masked means and the maxima. hit_max keeps its `& ~failed`.
```

- **Newton passes the same mask in both routes.**
  `counted = None if cells is None else self.gather_acting(cells, cells)`. In route 1 that is
  the acting cells on the grid. In route 2 it is the all-true mask of the gathered shape, so the
  values equal today's. No branch on the route is written.
- **With no filter and no run mask** (`cells is None`), the statistics are those of the branch:
  every cell, with the failed cells left out of `hit_max_iter_frac` only.
- **The guard `root.iterations.numel() > 0` stays** (`newton.py:156`). In route 2 a filter
  that keeps no cell gathers an empty tensor, whose maximum is an error. In route 1 the same
  filter gives an all-false mask, and the statistics are zeros.
- **What stays exact between the routes.** `iter_mean`, `iter_p95`, `iter_max`,
  `converged_frac`, `residual_max` and `hit_max_iter_frac` are integer counts or maxima. Their
  values are bit-identical in the two routes. `clamp_frac` and `fallback_frac` sum
  `1 / passes` in a different order, so they agree to roundoff.
- **The FLOP count still counts the work done.** In route 1 Newton iterates every cell, and its
  FLOPs say so. The statistics describe the acting cells; the FLOPs describe the cost.

## Order of work

### Task 1: The config field and the switch in `BaseCollision`

**Files:**
- Modify: `neurde/config/collisions/common/base_collision.py:39-68`,
  `neurde/config/collisions/entropic/numeric/newton.py:22-35`
- Modify: `common/base_collision.py:88-125, 177-215, 469-534`
- Modify: the class flags at `mrt/mrt.py:89`, `entropic/numeric/piecewise.py:56`,
  `entropic/numeric/entropy_limiter.py:82`, `kbc/kbc.py:187`, `entropic/learned/mlp.py:93-95`
- Test: `tests/solver/lbm/collisions/common/test_acting_cells.py`, `tests/config/` (the test of
  the collision configs)

**Interfaces:**
- Produces: `CollisionConfigBase.evaluate_on_filtered: bool`;
  `BaseCollision.gather_acting(field, cells, outside=None) -> Tensor`;
  `BaseCollision.scatter_acting(values, cells, outside) -> Tensor`. No class has
  `gathers_acting`.

- [ ] **Step 1: Create the build branch** from `main` after the merge
      (`git switch -c collision_gather_route`). Copy this note into `docs/notes/plans/` and run
      `python scripts/notes_index.py`.
- [ ] **Step 2: Record the baseline.**
      `/pscratch/sd/k/khegazy/neurde/gate/collision_gather_route/baseline.py` runs on CPU, in
      float64, the eight collisions that accept a filter (`SKIPPING` of `test_acting_cells.py`,
      the KBC MLP, the entropic MLP, Corbetta). It runs each once with `median_departure_filter()`
      and once with a run mask. It saves `F_collided`, `entropic_scale`, `stability_eps`,
      `nonequilibrium_entropy`, Newton's iteration map and Newton's eight statistics.
- [ ] **Step 3: Write the failing tests.** Parametrize the three gather tests (lines 171-216)
      over `route in (1, 2)`, built with `+collision.evaluate_on_filtered=<bool>`, and add:

```python
def test_only_newton_gathers_by_default():
    # For each config class in COLLISION_CONFIGS: the default of evaluate_on_filtered is True for
    # EntropicNewtonCollision and False for every other.

def test_a_collision_that_refuses_a_filter_refuses_to_gather():
    with pytest.raises(ValueError, match="evaluate_on_filtered"):
        fresh_solver_for(CASE, "collision=bgk/bgk", "+collision.evaluate_on_filtered=true")

def test_route_one_gives_the_outside_value_to_what_the_other_cells_read():
    # route 1, per_batch_cells(): gather_acting(field, cells, 0.0) equals
    # torch.where(cells, field, 0.0); with outside=None it is field itself.

def test_the_gathered_mask_of_the_acting_cells_is_all_true():
    # route 2: gather_acting(cells, cells) has shape (1, 1, n, 1) and is all True.

def test_no_class_has_the_flag_gathers_acting():
    # For every class in COLLISION_REGISTRY: not hasattr(cls, "gathers_acting").
```

- [ ] **Step 4: Run them.** `pytest tests/solver/lbm/collisions/common/test_acting_cells.py -q`.
      Expected: the new tests FAIL (unknown key `evaluate_on_filtered`).
- [ ] **Step 5: Implement** the field, Newton's default, the exemption, the refusal in
      `check_filter`, the two helpers, and delete the five class flags. The entropic MLP keeps
      its body for now; its line 95 goes.
- [ ] **Step 6: Run** `pytest tests/solver/lbm/collisions tests/config -q`. Expected: PASS,
      except the entropic MLP test that a filter gathers (line 296), which Task 2 rewrites.
- [ ] **Step 7: Commit** ("Choose whether a collision gathers its acting cells in its config").

### Task 2: Every method is correct in both routes

**Files:**
- Modify: `neurde/simulation/statistics.py:30-55`
- Modify: `entropic/numeric/newton.py:155-165, 235-272`, `entropic/learned/mlp.py:98-122`,
  `kbc/learned/mlp.py:90-113`, `learned/corbetta.py:270-285`,
  `entropic/numeric/entropy_limiter.py:166-255`
- Modify: the docstrings that describe a route: `common/base_collision.py:100-125` (the old
  flag), `entropic/entropic.py:122-130, 228`, `kbc/kbc.py:471`,
  `common/learned_collision.py:189`, `filters/__init__.py:7`, and the method docstrings of the
  five files above
- Test: `tests/simulation/test_statistics.py`,
  `tests/solver/lbm/collisions/common/test_acting_cells.py`,
  `tests/solver/lbm/collisions/entropic/learned/test_mlp.py`,
  `tests/solver/lbm/collisions/learned/test_corbetta.py`

**Interfaces:**
- Consumes: the field and the two helpers of Task 1.
- Produces: no method calls `torch.where(cells, ...)`.
  `iter_stats_on_device(steps_used, *, max_steps, cells=None)` and
  `EntropicNewtonRaphson.step_stats(root, failed, cells=None)`, both returning the shapes of
  today.

- [ ] **Step 1: Write the failing tests.**

```python
ROUTED = {**SKIPPING, "kbc_mlp": ..., "entropic_mlp": ...}
# Corbetta runs in route 1 only (answer 8).

def test_corbetta_refuses_to_evaluate_on_the_filtered_cells():
    with pytest.raises(ValueError, match="evaluate_on_filtered"):
        standalone_collision_for(CASE, "model=corbetta", "+model.collision.evaluate_on_filtered=true")

@pytest.mark.parametrize("name", ROUTED)
def test_the_two_routes_agree(name):
    # The same collision with evaluate_on_filtered false and true, on skipping_carrier(), once
    # with median_departure_filter() and once with a run mask. Every output is equal:
    # torch.equal for the numeric methods, assert_close(rtol=0, atol=1e-14) for the two
    # MLPs (a network of a different row count may round differently).

@pytest.mark.parametrize("name", ROUTED)
@pytest.mark.parametrize("route", [1, 2])
def test_a_method_computes_its_acting_cells_and_gives_the_others_its_types_value(name, route):
    # Today's test (line 285), over both routes and the two MLPs. Corbetta joins it in
    # route 1 only.

# tests/simulation/test_statistics.py
def test_masked_iteration_statistics_equal_those_of_the_masked_cells_alone():
    steps = torch.tensor([[0, 3, 5, 1], [2, 2, 7, 0]], dtype=torch.int32)
    cells = torch.tensor([[True, False, True, True], [False, True, True, False]])
    assert torch.equal(
        iter_stats_on_device(steps, max_steps=8, cells=cells),
        iter_stats_on_device(steps[cells], max_steps=8),
    )

def test_masked_iteration_statistics_of_no_cell_are_zero():
    steps = torch.ones((2, 4), dtype=torch.int32)
    none = torch.zeros((2, 4), dtype=torch.bool)
    assert torch.equal(
        iter_stats_on_device(steps, max_steps=8, cells=none), torch.zeros(3, dtype=torch.float64)
    )

# tests/solver/lbm/collisions/common/test_acting_cells.py
@pytest.mark.parametrize("cells_from", ["filter", "run_mask"])
def test_newton_records_the_same_statistics_in_both_routes(cells_from):
    # Newton with evaluate_on_filtered false and true, statistics on, on skipping_carrier()
    # with median_departure_filter() or with a run mask whose solid cells hold a population
    # that does not converge (F far from Feq). The recorded lbm.entropic samples agree:
    # torch.equal on iter_mean, iter_p95, iter_max, converged_frac, residual_max and
    # hit_max_iter_frac; assert_close(rtol=1e-15, atol=0) on clamp_frac and fallback_frac.
    # In route 1, iter_max is that of the acting cells, below max_iterations, so the solid
    # cells did not set it.

def test_newton_records_zeros_in_route_one_when_its_filter_selects_no_cell():
    # The twin of the test at line 495, with evaluate_on_filtered false: the sample is
    # all zeros and finite.
```

      In `test_mlp.py`, replace `test_the_mlp_gathers_its_acting_cells_only_when_it_has_a_filter`
      (line 296) with `test_the_network_reads_the_cells_its_route_gives`: with a filter, 16 rows in
      route 1 and 12 in route 2. Parametrize
      `test_a_nan_in_a_solid_cell_reaches_no_fluid_value_and_no_gradient` (line 311) over both
      routes.

- [ ] **Step 2: Run them.** `pytest tests/solver/lbm/collisions -q`. Expected: the KBC MLP and
      the limiter FAIL in route 2 (a shape error), Corbetta's refusal test FAILS, the
      two statistics tests FAIL (`cells` is an unexpected keyword), and the Newton statistics
      tests FAIL in route 1 (the solid cells set `iter_max`).
- [ ] **Step 3: Implement** the bodies of [the table](#what-each-method-writes).
- [ ] **Step 4: Check that no method branches on the route.**
      `grep -rn "torch.where(cells\|gathers_acting\|config.evaluate_on_filtered" neurde/solver/lbm/collisions`
      gives only `common/base_collision.py`.
- [ ] **Step 5: Run** `pytest tests/solver/lbm/collisions tests/simulation -q`. Expected: PASS.
- [ ] **Step 6: Compare with the baseline.** `baseline.py --compare`. Expected: bit-identical,
      except the filtered entropic MLP and Corbetta, which moved to route 1. Record their largest
      difference; it is expected near `1e-15` in float64, which is a guess, not a measurement.
- [ ] **Step 7: Commit** ("Make every collision that accepts a filter correct in both routes").

### Task 3: The default route of a filtered collision compiles whole

**Files:**
- Modify: `tests/solver/lbm/test_compiled_step.py:136-170`

- [ ] **Step 1: Add the cases** to `SKIPPING_SOLIDS`, with
      `FILTER = "{type: threshold, variable: density, cutoff: 1.0}"`:
      `entropic_mlp_filtered` (`model=entropic_mlp`, `collision=entropic/numeric/piecewise`,
      `+model.collision.filter=FILTER`), `corbetta` and `corbetta_filtered` (`model=corbetta`,
      `model.collision.populations=[F]`, `collision=bgk/bgk`, the second with the filter), and
      `newton_filtered` (`collision=entropic/numeric/newton`, `+collision.filter=FILTER`). The
      `collision=bgk/bgk` beside Corbetta is a guess at a case collision it composes with; if the
      cylinder refuses Corbetta, use the case of
      `test_a_batch_of_an_obstacle_case_holding_the_run_mask_runs_through_the_mlp` and say so in
      the PR. Newton breaks the graph by `torch.compiler.disable`, which the test ignores: it
      counts only breaks that name a dynamic shape.
- [ ] **Step 2: Run it on the merged base before Task 1** (a second worktree). Expected:
      `entropic_mlp_filtered` and `corbetta_filtered` FAIL with a "Dynamic shape" break. Record
      the result in the PR; it confirms the motive on this code.
- [ ] **Step 3: Run it on the branch.**
      `pytest tests/solver/lbm/test_compiled_step.py -k solid -v`. Expected: PASS.
- [ ] **Step 4: Commit** ("Test that a filtered collision compiles at its default route").

### Task 4: Documentation and the full suite

**Files:**
- Modify: `docs/api/collisions.qmd:481-489`
- Modify: `docs/notes/plans/normalization_schemes.md` (or the doc it became on merge), the row of
  `BaseCollision.gathers_acting` (line 279) and the pseudocode near lines 1248-1269
- Delete or convert this note, as `AGENTS.md` asks of a built plan

- [ ] **Step 1: Rewrite the API page.** A learned method that accepts a filter takes
      `cells = self.acting_cells(fields)`, reads `self.gather_acting(features, cells, 0.0)`,
      normalizes with `cells=self.gather_acting(cells, cells)`, and writes
      `self.scatter_acting(scale, cells, 2.0)`. One sentence names `evaluate_on_filtered` in the config
      and when to set it.
- [ ] **Step 2: Update the normalization note** where it names the class flag.
- [ ] **Step 3: Run** `python scripts/notes_index.py`, `ruff check`, `ruff format --check`,
      `ty check` and `pytest -q`. Expected: all pass.
- [ ] **Step 4: Commit** ("Document the two routes of a collision") and push the branch under
      its own name.

## Review focus

1. **A filter that keeps every cell.** Both routes must equal the unfiltered collision bit for
   bit. Add `cutoff = -inf` to `test_the_two_routes_agree`.
2. **A filter that differs per sample.** `gather_acting(cells, cells)` and the `outside`
   argument must broadcast a `(batch, 1, *grid)` mask. `per_batch_cells()` in Task 1 covers it.
3. **A filter that keeps no cell, in route 2.** Newton's existing test (line 495) must still
   pass, and the two MLPs must return the outside value everywhere without an empty-tensor
   error. Add those two to it.
4. **A reduced-precision network in each route.** `scatter_acting` must return the physics
   dtype when the network wrote `bfloat16`. Parametrize
   `test_a_reduced_precision_network_is_handed_its_dtype_and_returns_the_physics` over routes,
   with a filter, and assert `entropic_scale.dtype == model.numeric.dtype`.
5. **A checkpoint saved in one route and loaded in the other.** The interface check must accept
   it. Add a test in `tests/checkpoints/` that saves an entropic MLP with `evaluate_on_filtered: false`
   and loads it with `true`.

## Open questions

1. **Does answer 8 reach the two MLPs and the entropy limiter?** Answer 8 removes the zero
   input from Corbetta. The same zero input is on the branch in three other places, from PR 7
   (`faf737e`): both MLPs set their features to zero outside the acting cells
   (`entropic/learned/mlp.py:112-113`, `kbc/learned/mlp.py:105-106`), and the limiter sets its
   entropy to zero there (`entropy_limiter.py:241-245`). The plan routes those three through the
   `outside` argument of `gather_acting`. If they go too, the `outside` argument goes, and two
   tests of the branch stop holding:
   `test_a_nan_in_a_solid_cell_reaches_no_fluid_value_and_no_gradient` (`test_mlp.py:311`) and
   `test_a_solid_cell_at_equilibrium_gives_no_nan_gradient_to_the_smooth_limiter`
   (`test_acting_cells.py:510`). The second guards a `nan` gradient that a solid cell at
   equilibrium gives today, with no `nan` in the data. The plan keeps the three until the
   maintainer answers.

## What does not change

- The filter registry, the filter configs and the equilibrium that a filter sees.
- `acting_cells`, `has_acting_cells`, `method_filter`, `repair_output` and KBC's split when some
  cells do not act.
- The outside value of each type.
- The refusal of a scheme that couples cells beside a filter (`learned_collision.py:138`).

## What changes on purpose

1. **A filtered entropic MLP and a filtered Corbetta compute every cell by default.** Their
   compiled step loses its dynamic shape, and their outputs agree with the branch to roundoff.
   The entropic MLP gets the branch's behaviour back with `evaluate_on_filtered: true`.
   Corbetta refuses that setting.
2. **A run mask without a filter follows the field too.** On the branch the entropic MLP gathered
   only under a filter. Now `evaluate_on_filtered: true` gathers the fluid cells as well.

## Confidence

- **Sure.** These facts were read directly on `750c956`:
  - The route is chosen in three places.
  - The KBC MLP and the limiter work in route 1 only.
  - Newton's `entropic_scale` is compiler-disabled.
  - Every method that runs outside the compiler, other than Newton, refuses a filter.
- **Likely, to be checked by Task 2.** The numeric methods give bit-identical outputs in both
  routes, because each computes cell by cell. Newton's six integer statistics are bit-identical
  in both routes under the mask, because a converged cell is frozen in the solve
  (`entropy_root.py`, near line 554) and integer sums below `2^53` are exact in float64.
- **Unsure.** The size of the roundoff of the learned methods between routes. Whether
  `corbetta_filtered` breaks the graph on the merged code; Task 3, step 2 checks it. Whether
  the cylinder case composes with Corbetta.
- **My own reasoning, not from a source.** The `outside` argument on the gather. The
  `gather_acting(cells, cells)` idiom for the normalization's cells.

## Connections

- PR 7 (`faf737e`) moved MRT, KBC, piecewise, the limiter and the unfiltered entropic MLP to
  route 1 by a class flag. This plan turns that flag into a config choice.
- [normalization_schemes.md](normalization_schemes.md) names the class flag and the entropic
  MLP's branch.
- [forced_filter_mask_equilibrium_differs_by_collision.md](../issues/forced_filter_mask_equilibrium_differs_by_collision.md)
  is untouched.
