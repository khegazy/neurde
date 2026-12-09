---
kind: decision
area: logging
status: decided
opened: 2026-11-22
---

# W&B Eval Tables are not the tracker's table

**Status:** decided not to log forecasts as `wandb.EvalTable`; the tracker's `log_table`
is a plain `wandb.Table` (a JSON artifact in MLflow).

An Eval Table aligns the examples of several runs and shows the score of each against a
reference run, which is the comparison a forecast study wants (two checkpoints, one row
per horizon). It exists in `wandb` 0.30 and 0.31, tried on 2026-11-22:

- It needs `wandb[eval-table]`, which installs `weave>=0.52.41` and a hosted CoreWeave
  evaluations client. It is the one W&B feature of the tracker that is not the open
  client logging to the tracking service, and Weave's own surface is moving (CoreWeave
  now recommends Agent Lens for agent tracing).
- The service rejected a table with a null score cell (`400 invalid_request`), although
  the documentation says null scores are excluded. A forecast that goes non-finite has to
  leave its later horizons out, so two runs do not always have the same examples.
- MLflow has no counterpart, so the tracker's interface cannot take it.
- A forecast holds a handful of horizons (the studies used six), so a table has a handful
  of examples and the deltas of a hand-built table are as readable.

**Revisit when** a table has many examples (a row per step, several starts) and the
dependency has settled. The call is
`wandb.EvalTable(dataframe=df, input_columns=[...], output_columns=[...], score_columns=[...])`
logged as `run.log({key: table})`, from an environment with the extra installed; the rows
`neurde.evaluation.forecast_table.forecast_table` builds are the data frame.
