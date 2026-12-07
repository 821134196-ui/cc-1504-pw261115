# Time-range windows over a partitionable columnar executor

A small, dependency-free Python engine that computes **time-range windows** on
a columnar table that is cut into partitions. Partitions are ordered by
`(time, row_id)` and may **overlap the time ranges** a window needs, so a
partition's window often requires rows owned by its neighbours.

The planner chooses between two strategies for that boundary data:

* **`boundary_carry`** — keep the incoming layout and ship each worker only the
  neighbour rows (“boundary records”) its windows can reach.
* **`repartition`** — re-shuffle once into a uniform, time-aligned layout with
  wider partitions so windows stay local and much smaller boundaries are
  shipped.

When the overlap is too wide to fit (a dense table with a wide window), every
carried boundary is nearly the whole table, the planner detects that the carry
plan violates its memory/carry budgets, and switches to repartition.

The executor also reports, per window, which rows can finish **before any
boundary data arrives**, and it is **abortable**: if a worker dies, `resume`
recomputes exactly the partitions that were not committed, and the ledger makes
the recomputed range auditable.

Everything is verified against a **single-machine ordering** — the same rows in
`(time, row_id)` order with exactly equal values — and the **cross-process read
volume** (rows/bytes shipped to workers) is measured, not estimated.

## Quick start

```bash
# full story on the shared pathological sample (4000 rows)
python3 scripts/run_sample.py

# the "overlap too wide to fit" case: dense time domain, wide window
python3 scripts/run_sample.py --rows 1600 --span 120 --windows short

# A/B the forced strategies on the same data
python3 scripts/run_sample.py --force boundary_carry --windows mixed --no-abort
python3 scripts/run_sample.py --force repartition   --windows mixed --no-abort

# time-ordered but overlapping input partitions (deduplicated on output)
python3 scripts/run_sample.py --rows 800 --base-target-rows 80 \
    --overlap-rows 20 --windows mixed --no-abort

# tests (stdlib unittest, no pytest needed)
python3 -m unittest discover -s tests -p 'test_*.py'
```

`scripts/run_sample.py` prints the plan comparison, the per-partition boundary
volumes, the early-completion report, the verification against the reference,
and an abort→resume cycle with its recomputed range. `--json` emits the whole
report for diffing.

## Package layout

| module | responsibility |
| --- | --- |
| `columnar/schema.py` | column/type descriptors, `(time, row_id)` ordering contract |
| `columnar/frames.py` | columnar batches, slicing/concat, wire encode/decode, digest |
| `columnar/table.py` | in-memory column store, total order by `(time, row_id)` |
| `columnar/samples.py` | the shared pathological sample (duplicate times + skew) |
| `columnar/windows.py` | window specs, exact columnar kernel, result schema |
| `columnar/segments.py` | deterministic `(time, row_id)` partitions; row vs time cuts |
| `columnar/planner.py` | cost/budget model choosing carry vs repartition; early report |
| `columnar/executor.py` | multi-process execution, abort/resume, read-volume ledger |
| `columnar/reference.py` | single-machine reference + row-for-row comparison |

## Window semantics

A window is **anchored on every row** and described by offsets against the
anchor's `time`:

```
inclusive :  T in [t + start, t + end]
half_open :  T in [t + start, t + end)
```

`start <= 0 <= end` is required, so the anchor is always in its own window.
Aggregates: `count`, `sum`, `mean`, `min`, `max`. Because bounds are *time
values*, a window at a duplicate timestamp picks up **every** row with that
timestamp — including rows on the other side of a partition cut. That is the
cross-partition case the whole design is about.

Sums use an integer prefix (values scaled by 1e-6) so the same window gives a
**bit-identical** result whether it is computed on the whole table or on a
re-sliced partition. `min`/`max` use a sparse table, so a 600-unit window costs
O(1) per anchor rather than O(window rows).

## Partitioning and the `(time, row_id)` contract

Partitions are half-open **key** ranges `[lo_key, hi_key)`. Using the composite
`(time, row_id)` key (instead of plain time) means:

* cuts are deterministic even inside a run of equal timestamps;
* a partition's boundary rows are a contiguous slice in key order, so they can
  be shipped to a neighbour without copying the whole partition;
* `segment_by_time(snap=True)` moves a cut to the end of a duplicate-time group,
  trading even partition sizes for zero-carry cuts.

`segment_by_rows` (the incoming layout) may split a duplicate-time group;
`segment_by_time` keeps groups whole. The planner builds candidates with both.

`segment_by_rows(..., overlap_rows=N)` makes adjacent partitions **overlap**:
they stay time-ordered but share `N` boundary records. That is the literal
"time-ordered but overlapping" input — the executor computes those rows in both
partitions but `RunResult.frame()` deduplicates by `row_id`, so every record
appears exactly once in the output. The ledger's `owned_rows` is larger than
`table.num_rows` in that case, and `early_completion_report` reports
`duplicate_owned_rows`, making the double work visible.

## Planner decision

`make_plan(table, specs, workers, base_target_rows, …)` evaluates candidate
layouts and returns a `Decision` with every candidate's numbers:

* **peak task bytes** (owned + boundary) must fit `memory_budget_bytes`;
* **total boundary bytes** must fit `max_carry_bytes`; fine layouts duplicate
  the same boundary many times, which is what blows this budget;
* **estimated makespan** (greedy LPT over scan bytes + a serial reshuffle stage
  for repartition) picks the cheapest *feasible* candidate.

If no candidate fits, it raises `PlanInfeasible`. `force=` pins a strategy for
A/B measurement: a forced carry plan may exceed the carry budget, and the
`Decision` says so via `chosen.reason` instead of hiding it.

Run `scripts/run_sample.py` to see the table of candidates, e.g. on the dense
sample the carry plan carries ~4.8× more bytes than the chosen repartition plan
and is flagged infeasible.

## Early completion

Before any boundary request, the worker classifies **per window**: a spec's
window at a row is `early` when its whole span lies inside the owned range.
Those rows are computed and sent immediately (`EARLY` messages), one batch per
window; only the remainder waits for the shipped halo. The ledger publishes
`early_rows_by_spec`, so it is explicit *which windows can finish early* — the
short window typically completes on most rows, a window wider than a partition
on almost none.

## Abort and resume

Workers run in `spawn`-ed processes. `execute_plan(..., kill_at=N)` aborts
after N partitions commit: running workers get `SIGKILL`, queued ones never
start, and the supervisor raises `ExecutionAborted` with the ledger.

A worker that dies *on its own* (external SIGKILL, OOM, crash) also aborts the
attempt — it is never silently dropped as "not committed". `crash_positions`
exists for tests to inject that path deterministically.

* `recompute_partition_ids(aborted)` is exactly `all − committed`.
* `resume(...)` re-runs only that set; committed output frames are carried
  over untouched.
* `RunResult.ledger()` records per-partition owned range, scan range, halo
  rows/bytes, the committed flag and a content digest, plus total wire bytes.

The abort/resume test asserts the recomputed set equals the uncommitted set,
that resumed output matches the single-machine reference, and that the resume
attempt ships fewer bytes than a fresh full run.

## Verification

`columnar/reference.py` computes every window on the whole ordered table.
`compare_frames` checks row count, `(time, row_id)` order, and every value
(bit-exact; a tolerance knob exists only for the non-exact float fallback).
`tests/test_executor.py` and `tests/test_strategies.py` run this comparison for
both strategies, across process boundaries, and after an abst→resume cycle.
