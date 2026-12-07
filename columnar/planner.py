"""Partition-shape planning for time-range windows.

Two ways to make a window executor correct across partitions:

``boundary_carry``
    Keep the incoming partition layout. Every partition additionally reads the
    rows from its neighbours that any window may reach. Each partition emits
    only its *owned* rows. Cost = duplicated boundary reads (and, if the
    layout is remote, boundary bytes crossing the process boundary).

``repartition``
    Re-shuffle the table once into a uniform, time-aligned layout with wider
    partitions, so each partition's windows are (mostly) local. Cost = one
    shuffle pass, then much smaller boundary buffers. This is the remedy when
    the overlap is "too wide to fit": with a long window and a fine incoming
    layout almost every partition would have to carry almost the whole table.

The planner evaluates candidates against two hard budgets and one soft cost:

* ``memory_budget_bytes`` -- max bytes (owned + boundary) a single worker holds.
  A carry candidate whose boundary alone is as big as the table cannot fit.
* ``max_carry_bytes`` -- max *total* boundary bytes shipped across the job.
  Fine layouts duplicate the same boundary many times; this is what blows up.
* estimated **makespan** in bytes-per-worker, including a serial reshuffle
  stage for repartition. Fewer partitions save boundary duplication but also
  leave workers idle, which the makespan model captures.

Every estimate is explainable in the returned :class:`Decision`, and the
executor recomputes the exact numbers from the frames it actually ships.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .segments import PartitionPlan, segment_by_rows, segment_by_time
from .table import Table
from .windows import WindowSpec, union_bounds

# Fixed per-task scheduling overhead (bytes-equivalent). Small but nonzero so
# the planner prefers fewer boundary buffers when the data volumes tie.
TASK_OVERHEAD_BYTES = 4096


def _cell_size(value: object) -> int:
    if value is None:
        return 8
    if isinstance(value, bool):
        return 9
    if isinstance(value, (int, float)):
        return 8
    if isinstance(value, bytes):
        return len(value) + 8
    return len(str(value).encode()) + 8


def _row_byte_sizes(table: Table) -> List[int]:
    """Approximate serialized row size from the actual column values.

    Column-name agnostic: every column contributes its own encoded width, so
    the planner works on any schema, not just the bundled sample.
    """
    names = table.schema.names
    columns = [table.column(name) for name in names]
    sizes: List[int] = []
    for i in range(table.num_rows):
        sizes.append(sum(_cell_size(col[i]) for col in columns))
    return sizes


class _Sizer:
    def __init__(self, table: Table):
        self._prefix = [0]
        total = 0
        for size in _row_byte_sizes(table):
            total += size
            self._prefix.append(total)

    def rows(self, start: int, end: int) -> int:
        if end < start:
            raise ValueError("negative byte range")
        return self._prefix[end] - self._prefix[start]

    @property
    def total(self) -> int:
        return self._prefix[-1]


@dataclass(frozen=True)
class PartitionTask:
    """What one worker needs to compute one partition."""

    partition_id: int
    owned_start: int
    owned_end: int
    scan_start: int
    scan_end: int
    left_edge_complete: bool      # owned_start is at the start of its time group
    right_edge_complete: bool     # owned_end is at the end of its time group
    local_rows: Dict[str, int]    # per-spec owned rows answerable with owned data only
    early_specs: Tuple[str, ...]  # specs for which *all* owned rows are local
    owned_est_bytes: int
    halo_est_bytes: int

    @property
    def owned_rows(self) -> int:
        return self.owned_end - self.owned_start

    @property
    def halo_rows(self) -> int:
        return (self.owned_start - self.scan_start) + (self.scan_end - self.owned_end)

    @property
    def scan_rows(self) -> int:
        return self.scan_end - self.scan_start

    def to_wire(self) -> dict:
        return {
            "partition_id": self.partition_id,
            "owned_start": self.owned_start,
            "owned_end": self.owned_end,
            "scan_start": self.scan_start,
            "scan_end": self.scan_end,
            "left_edge_complete": self.left_edge_complete,
            "right_edge_complete": self.right_edge_complete,
            "local_rows": self.local_rows,
            "early_specs": list(self.early_specs),
            "owned_est_bytes": self.owned_est_bytes,
            "halo_est_bytes": self.halo_est_bytes,
        }

    @classmethod
    def from_wire(cls, data: dict) -> "PartitionTask":
        return cls(
            data["partition_id"], data["owned_start"], data["owned_end"],
            data["scan_start"], data["scan_end"],
            data["left_edge_complete"], data["right_edge_complete"],
            dict(data["local_rows"]), tuple(data["early_specs"]),
            data["owned_est_bytes"], data["halo_est_bytes"],
        )


@dataclass
class Candidate:
    strategy: str
    plan: PartitionPlan
    tasks: List[PartitionTask]
    makespan: float
    shuffle_bytes: int
    total_scan_bytes: int
    total_halo_bytes: int
    peak_task_bytes: int
    feasible: bool
    reason: str
    max_partition_rows: int = 0
    min_partition_rows: int = 0

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "partitions": len(self.tasks),
            "makespan_units": round(self.makespan, 1),
            "shuffle_bytes": self.shuffle_bytes,
            "scan_bytes": self.total_scan_bytes,
            "halo_bytes": self.total_halo_bytes,
            "peak_task_bytes": self.peak_task_bytes,
            "max_partition_rows": self.max_partition_rows,
            "min_partition_rows": self.min_partition_rows,
            "feasible": self.feasible,
            "reason": self.reason,
        }


@dataclass
class Decision:
    chosen: Candidate
    candidates: List[Candidate]
    budgets: Dict[str, int]
    workers: int
    table_bytes: int
    forced: Optional[str] = None

    def explain(self) -> str:
        lines = [f"workers={self.workers} table_bytes={self.table_bytes} "
                 f"budgets={self.budgets}"]
        for cand in self.candidates:
            mark = "*" if cand is self.chosen else " "
            lines.append(f" {mark} {cand.strategy:<15} p={len(cand.tasks):>3} "
                         f"scan={cand.total_scan_bytes:>9} halo={cand.total_halo_bytes:>9} "
                         f"peak={cand.peak_task_bytes:>8} cost={cand.makespan:>11.1f} "
                         f"feasible={cand.feasible} ({cand.reason})")
        if self.forced:
            lines.append(f" forced strategy: {self.forced}")
        return "\n".join(lines)


def _local_rows_for(task_range: Tuple[int, int], table: Table,
                    specs: Sequence[WindowSpec]) -> Tuple[Dict[str, int], Tuple[str, ...]]:
    a, b = task_range
    times = table.time_values()
    counts: Dict[str, int] = {}
    for spec in specs:
        n_local = 0
        for offset in range(a, b):
            t = times[offset]
            lo = bisect.bisect_left(times, t + spec.start)
            hi = spec.upper_index(times, t + spec.end)
            if lo >= a and hi <= b:
                n_local += 1
        counts[spec.name] = n_local
    early = tuple(spec.name for spec in specs if counts[spec.name] >= (b - a))
    return counts, early


def _scan_range(table: Table, a: int, b: int,
                specs: Sequence[WindowSpec]) -> Tuple[int, int]:
    """Union of all window reach over the owned range ``[a, b)``."""
    times = table.time_values()
    n = table.num_rows
    lo_key = times[a] + union_bounds(specs)[0]
    hi_key = times[b - 1] + union_bounds(specs)[1]
    scan_start = max(0, bisect.bisect_left(times, lo_key))
    # Conservative upper bound for both modes; half_open simply reads a little
    # extra, which the planner accounts for but never changes results.
    scan_end = min(n, bisect.bisect_right(times, hi_key))
    return scan_start, scan_end


def _time_group_bounds(times: Sequence[object], index: int) -> Tuple[int, int]:
    """Row range of the time group containing ``index``."""
    t = times[index]
    lo = bisect.bisect_left(times, t)
    hi = bisect.bisect_right(times, t)
    return lo, hi


def build_tasks(table: Table, plan: PartitionPlan, specs: Sequence[WindowSpec],
                sizer: _Sizer) -> List[PartitionTask]:
    times = table.time_values()
    n = table.num_rows
    tasks: List[PartitionTask] = []
    for seg in plan.segments:
        if seg.num_rows == 0:
            continue
        a, b = seg.row_start, seg.row_end
        scan_start, scan_end = _scan_range(table, a, b, specs)
        local, early = _local_rows_for((a, b), table, specs)
        left_lo, _ = _time_group_bounds(times, a)
        _, right_hi = _time_group_bounds(times, b - 1)
        tasks.append(PartitionTask(
            partition_id=seg.partition_id,
            owned_start=a, owned_end=b,
            scan_start=scan_start, scan_end=scan_end,
            left_edge_complete=(a == 0 or left_lo <= a),
            right_edge_complete=(b >= n or right_hi >= b),
            local_rows=local, early_specs=early,
            owned_est_bytes=sizer.rows(a, b),
            halo_est_bytes=sizer.rows(scan_start, a) + sizer.rows(b, scan_end),
        ))
    return tasks


def _makespan(tasks: Sequence[PartitionTask], workers: int) -> float:
    """Greedy LPT assignment of tasks by scan bytes; returns the busiest load."""
    if not tasks:
        return 0.0
    workers = max(1, min(workers, len(tasks)))
    loads = [0.0] * workers
    for task in sorted(tasks, key=lambda t: t.owned_est_bytes + t.halo_est_bytes,
                       reverse=True):
        target = min(range(workers), key=loads.__getitem__)
        loads[target] += (task.owned_est_bytes + task.halo_est_bytes + TASK_OVERHEAD_BYTES)
    return max(loads)


def _candidate(table: Table, strategy: str, plan: PartitionPlan,
               specs: Sequence[WindowSpec], sizer: _Sizer, workers: int,
               memory_budget: int, max_carry_bytes: int,
               shuffle_bytes: int = 0) -> Candidate:
    tasks = build_tasks(table, plan, specs, sizer)
    total_scan = sum(t.owned_est_bytes + t.halo_est_bytes for t in tasks)
    total_halo = sum(t.halo_est_bytes for t in tasks)
    peak = max((t.owned_est_bytes + t.halo_est_bytes for t in tasks), default=0)

    reasons = []
    if peak > memory_budget:
        reasons.append(f"peak task {peak} bytes > memory budget {memory_budget}")
    if total_halo > max_carry_bytes:
        reasons.append(f"total boundary {total_halo} bytes > carry budget {max_carry_bytes}")
    feasible = not reasons
    makespan = _makespan(tasks, workers)
    if shuffle_bytes:
        makespan += shuffle_bytes / max(1, min(workers, len(tasks) or 1))
    row_counts = [t.owned_rows for t in tasks] or [0]
    return Candidate(
        strategy=strategy, plan=plan, tasks=tasks,
        makespan=makespan, shuffle_bytes=shuffle_bytes,
        total_scan_bytes=total_scan, total_halo_bytes=total_halo,
        peak_task_bytes=peak, feasible=feasible,
        reason="ok" if feasible else "; ".join(reasons),
        max_partition_rows=max(row_counts), min_partition_rows=min(row_counts),
    )


DEFAULT_WORKERS = 8
DEFAULT_BASE_TARGET_ROWS = 250


def make_plan(
    table: Table,
    specs: Sequence[WindowSpec],
    *,
    workers: int = DEFAULT_WORKERS,
    base_target_rows: int = DEFAULT_BASE_TARGET_ROWS,
    repartition_max_factor: int = 64,
    memory_budget_bytes: Optional[int] = None,
    max_carry_bytes: Optional[int] = None,
    force: Optional[str] = None,
    overlap_rows: int = 0,
) -> Decision:
    """Choose between boundary carry and uniform repartition.

    ``force`` pins the strategy (used to compare the two on the same sample);
    a forced carry plan may exceed the carry budget, which is reported rather
    than hidden. ``overlap_rows`` makes the incoming layout's partitions
    overlap: that duplicates boundary work by design, and the planner's
    carry-budget check accounts for the extra owned rows.
    """
    if not specs:
        raise ValueError("at least one window spec is required")
    if force not in (None, "boundary_carry", "repartition"):
        raise ValueError(f"unknown force strategy {force!r}")
    if overlap_rows < 0:
        raise ValueError("overlap_rows must be non-negative")
    sizer = _Sizer(table)
    table_bytes = sizer.total
    if memory_budget_bytes is None:
        memory_budget_bytes = max(64 * 1024, int(table_bytes * 1.15))
    if max_carry_bytes is None:
        max_carry_bytes = max(32 * 1024, int(table_bytes * 2.0))
    budgets = {"memory_budget_bytes": memory_budget_bytes,
               "max_carry_bytes": max_carry_bytes}

    carry_plan = segment_by_rows(table, base_target_rows, strategy="row_balanced",
                                 overlap_rows=overlap_rows)
    candidates: List[Candidate] = []
    if force in (None, "boundary_carry"):
        candidates.append(_candidate(
            table, "boundary_carry", carry_plan, specs, sizer, workers,
            memory_budget_bytes, max_carry_bytes,
        ))

    if force in (None, "repartition"):
        n = table.num_rows
        factor = 1
        while factor <= repartition_max_factor and n > 0:
            target = base_target_rows * factor
            if target >= n:
                parts = 1
            else:
                parts = (n + target - 1) // target
            plan = segment_by_time(table, max(1, n // parts), snap=True,
                                   strategy=f"time_uniform_{parts}p")
            # Avoid evaluating the same partition count twice.
            seen = {(len(c.tasks), c.strategy) for c in candidates
                    if c.strategy == "repartition"}
            if (len(plan.segments), "repartition") not in seen:
                candidates.append(_candidate(
                    table, "repartition", plan, specs, sizer, workers,
                    memory_budget_bytes, max_carry_bytes,
                    shuffle_bytes=2 * table_bytes,
                ))
            factor *= 2
            if n <= base_target_rows:
                break

    if not candidates:
        raise ValueError("no candidate plan generated")
    if force is not None:
        chosen = next(c for c in candidates if c.strategy == force)
        # A forced strategy is an A/B baseline, not a production choice: it may
        # exceed the carry budget, and we say so via ``chosen.reason`` instead
        # of refusing. The memory budget still applies because it bounds what
        # a single worker can hold.
        if chosen.peak_task_bytes > memory_budget_bytes:
            raise PlanInfeasible(
                f"forced {force} cannot fit any worker in memory: {chosen.reason}")
        return Decision(chosen=chosen, candidates=candidates, budgets=budgets,
                        workers=workers, table_bytes=table_bytes, forced=force)

    feasible = [c for c in candidates if c.feasible]
    chosen = min(feasible, key=lambda c: (c.makespan, c.total_scan_bytes)) if feasible else None
    if chosen is None:
        detail = "; ".join(c.reason for c in candidates)
        raise PlanInfeasible(
            f"no candidate fits the budgets (memory={memory_budget_bytes}, "
            f"carry={max_carry_bytes}); {detail}"
        )
    return Decision(chosen=chosen, candidates=candidates, budgets=budgets,
                    workers=workers, table_bytes=table_bytes, forced=force)


class PlanInfeasible(RuntimeError):
    """No partition shape fits the configured memory / carry budgets."""


def early_completion_report(decision: Decision) -> dict:
    """Which windows (spec names) finish before any boundary data arrives."""
    per_spec: Dict[str, dict] = {}
    # Distinct owned rows; overlapping partitions would otherwise inflate the
    # denominator.
    distinct_owned = sum(len(range(t.owned_start, t.owned_end))
                         for t in decision.chosen.tasks)
    covered: set = set()
    for task in decision.chosen.tasks:
        covered.update(range(task.owned_start, task.owned_end))
    total_owned = len(covered)
    for task in decision.chosen.tasks:
        for spec_name, n_local in task.local_rows.items():
            entry = per_spec.setdefault(spec_name, {"local_rows": 0,
                                                    "early_partitions": 0,
                                                    "partitions": 0})
            entry["local_rows"] += n_local
            entry["partitions"] += 1
            if spec_name in task.early_specs:
                entry["early_partitions"] += 1
    for name, entry in per_spec.items():
        entry["owned_rows"] = total_owned
        entry["owned_rows_computed"] = distinct_owned
        entry["early_fraction"] = round(entry["local_rows"] / total_owned, 4) if total_owned else 0.0
        entry["completes_early"] = entry["early_partitions"] == entry["partitions"]
    return {
        "strategy": decision.chosen.strategy,
        "windows": per_spec,
        "partitions_without_carry": sum(1 for t in decision.chosen.tasks
                                        if not t.early_specs),
        "duplicate_owned_rows": distinct_owned - total_owned,
    }
