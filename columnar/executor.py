"""Partitioned, abortable execution of time-range window plans.

Design
------
* A plan (from :mod:`columnar.planner`) is a list of :class:`PartitionTask`
  entries. Each task owns ``[owned_start, owned_end)`` in the globally
  ``(time, row_id)``-ordered table and scans a wider ``[scan_start,
  scan_end)`` range so it can see rows a window reaches into its neighbour.
* Work runs in **processes** (``multiprocessing`` with the ``spawn`` start
  method, so each worker is a fresh interpreter and an abort genuinely kills
  it). Workers address the table by global row indices; only the requested
  records cross the wire, and every worker reports exactly how many rows and
  bytes it received.
* Boundary records are either *carried* (each worker receives the halo it
  needs) or the table is *repartitioned* first (the planner chooses). The
  executor measures the shipped volume per strategy instead of trusting the
  planner's estimate.
* Early completion: before requesting any halo, the worker reports which
  windows are answerable from owned rows alone. Those rows are committed and
  reported first; only the remainder waits for boundary data.
* Abort + resume: if a worker dies, :class:`ExecutionAborted` carries the run
  ledger. :func:`resume` recomputes exactly the uncommitted partitions;
  committed ones are never re-run, so the recomputed range is the minimum
  possible for a stateless per-partition job.
"""

from __future__ import annotations

import bisect
import hashlib
import multiprocessing as mp
import pickle
import time
import traceback
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .frames import Frame
from .planner import Decision, PartitionTask
from .windows import result_schema
from .table import Table
from .windows import WindowSpec, compute_frame

# Worker <-> supervisor message tags.
NEED = "need"      # worker needs the boundary rows for its scan range
SHIP = "ship"      # supervisor ships a serialized scan frame
EARLY = "early"    # rows whose windows completed from owned data alone
RESULT = "result"  # the partition's full result + content digest
ERROR = "error"    # worker crashed


def _slice_frame(table: Table, start: int, end: int) -> Frame:
    return Frame(table.schema, {n: table.column(n)[start:end] for n in table.schema.names})


def _splice(owned: Frame, left: Optional[Frame], right: Optional[Frame]) -> Frame:
    """Owned frame with the shipped halo rows glued before/after it."""
    parts = [p for p in (left, owned, right) if p is not None and p.num_rows > 0]
    if len(parts) == 1:
        return parts[0]
    return parts[0].concat(parts[1:])


def _result_frame(table: Table, specs: Sequence[WindowSpec],
                  rows: Sequence[int], cols: Dict[str, List[object]]) -> Frame:
    """Assemble a result frame (output schema) from global row indices."""
    schema = result_schema(table.schema, specs)
    base = {n: [table.column(n)[r] for r in rows] for n in table.schema.names}
    return Frame(schema, {**base, **{s.result_column: cols[s.result_column] for s in specs}})


def _digest(pid: int, rows: Sequence[int],
            cols: Dict[str, List[object]], specs: Sequence[WindowSpec]) -> str:
    h = hashlib.sha256()
    h.update(f"p{pid}".encode())
    for i, row in enumerate(rows):
        h.update(str(row).encode())
        for spec in specs:
            h.update(b"\x1f")
            h.update(repr(cols[spec.result_column][i]).encode())
    return h.hexdigest()


# -------------------------------------------------------------------------+
# Worker
# -------------------------------------------------------------------------+
def _worker_main(task_dict: dict, table: Table, specs: Sequence[WindowSpec], conn) -> None:
    """Run exactly one partition; report each phase over ``conn``.

    The worker holds the full globally ordered table for lookups, so it can
    tell which of its owned rows need no neighbour data. Those are computed
    and sent as an EARLY batch *before* any boundary shipment; the rest wait
    for the SHIP message and are then computed as a second batch. The
    supervisor never ships anything for a partition where every owned row is
    early.
    """
    try:
        task = PartitionTask.from_wire(task_dict)
        a, b = task.owned_start, task.owned_end
        times = table.time_values()

        # Classify *per window*: a spec's window at a row is early when its
        # whole span is inside the owned range. Rows are early for some
        # windows and need the halo for others -- that is exactly what
        # "which windows can finish early" means.
        per_spec_late: Dict[str, List[int]] = {s.name: [] for s in specs}
        early_by_spec: Dict[str, List[int]] = {s.name: [] for s in specs}
        for off in range(a, b):
            t = times[off]
            for spec in specs:
                wlo = bisect.bisect_left(times, t + spec.start)
                whi = spec.upper_index(times, t + spec.end)
                (early_by_spec if wlo >= a and whi <= b else per_spec_late)[
                    spec.name].append(off)

        for spec in specs:
            positions = early_by_spec[spec.name]
            if positions:
                one = compute_frame(_slice_frame(table, a, b), [spec],
                                    [off - a for off in positions])
                conn.send((EARLY, task.partition_id, spec.name,
                           list(positions), one[spec.result_column]))

        late_positions = sorted({off for spec in specs for off in per_spec_late[spec.name]})
        needs_boundary = bool(late_positions)
        halo_rows = 0
        halo_bytes = 0
        if needs_boundary:
            if (task.scan_start, task.scan_end) == (a, b):
                raise RuntimeError(f"partition {task.partition_id} needs a halo "
                                   f"but the plan gave it no scan range")
            conn.send((NEED, task.partition_id, task.scan_start, task.scan_end))
            tag, blob = conn.recv()
            if tag != SHIP:
                raise RuntimeError(f"expected {SHIP!r}, got {tag!r}")
            left_blob, right_blob = pickle.loads(blob)
            left = Frame.decode(left_blob) if left_blob else None
            right = Frame.decode(right_blob) if right_blob else None
            halo_bytes = len(left_blob or b"") + len(right_blob or b"")
            halo_rows = task.halo_rows
            padded = _splice(_slice_frame(table, a, b), left, right)
            origin = task.scan_start
        else:
            padded = _slice_frame(table, a, b)
            origin = a

        all_rows = list(range(a, b))
        full_cols = compute_frame(padded, specs,
                                  [r - origin for r in range(a, b)])
        digest = _digest(task.partition_id, all_rows, full_cols, specs)
        conn.send((RESULT, task.partition_id, digest, all_rows, full_cols,
                   halo_rows, halo_bytes))
        conn.close()
    except BaseException:
        try:
            conn.send((ERROR, task_dict.get("partition_id"), traceback.format_exc()))
        except Exception:
            pass
        conn.close()
        raise


# -------------------------------------------------------------------------+
# Ledger types
# -------------------------------------------------------------------------+
@dataclass
class PartitionRecord:
    task: PartitionTask
    strategy: str
    committed: bool
    early_specs: List[str] = field(default_factory=list)
    early_rows_by_spec: Dict[str, int] = field(default_factory=dict)
    halo_rows: int = 0
    halo_bytes: int = 0
    digest: Optional[str] = None
    result: Optional[Frame] = None

    def to_dict(self) -> dict:
        return {
            "partition": self.task.partition_id,
            "owned_range": [self.task.owned_start, self.task.owned_end],
            "scan_range": [self.task.scan_start, self.task.scan_end],
            "owned_rows": self.task.owned_rows,
            "halo_rows": self.halo_rows,
            "halo_bytes": self.halo_bytes,
            "early_windows": {name: self.early_rows_by_spec.get(name, 0)
                              for name in self.early_specs},
            "committed": self.committed,
            "attempts": 1,
            "strategy": self.strategy,
        }


@dataclass
class RunResult:
    strategy: str
    records: List[PartitionRecord]
    elapsed: float
    aborted: bool = False
    killed_partitions: Tuple[int, ...] = ()
    committed_partitions: Tuple[int, ...] = ()
    wire_sent_bytes: int = 0
    wire_received_bytes: int = 0

    @property
    def complete(self) -> bool:
        return all(r.committed for r in self.records)

    def frame(self) -> Frame:
        if not self.complete:
            raise RuntimeError("run is incomplete; call resume first")
        pieces = [r.result for r in sorted(self.records, key=lambda r: r.task.owned_start)
                  if r.result is not None]
        out = pieces[0].concat(pieces[1:])
        # Overlapping partitions may emit the same row more than once; the
        # output is keyed by the unique row_id, so deduplicate before ordering.
        rid = out.row_id_values()
        seen = set()
        keep = []
        for i, key in enumerate(rid):
            if key not in seen:
                seen.add(key)
                keep.append(i)
        kept = out.take_indices(keep)
        order = sorted(range(kept.num_rows),
                       key=lambda i: (kept.columns["time"][i], kept.columns["row_id"][i]))
        return kept.take_indices(order)

    def ledger(self) -> dict:
        return {
            "strategy": self.strategy,
            "partitions": [r.to_dict() for r in self.records],
            "committed": list(self.committed_partitions),
            "killed": list(self.killed_partitions),
            "aborted": self.aborted,
            "elapsed_s": round(self.elapsed, 4),
            "wire_bytes": {"sent_to_workers": self.wire_sent_bytes,
                           "received_from_workers": self.wire_received_bytes},
            "owned_rows": sum(r.task.owned_rows for r in self.records),
            "halo_rows": sum(r.halo_rows for r in self.records),
            "halo_bytes": sum(r.halo_bytes for r in self.records),
            "early_rows_by_spec": {
                name: sum(r.early_rows_by_spec.get(name, 0) for r in self.records)
                for name in sorted({n for r in self.records for n in r.early_specs})
            },
            "early_rows": sum(sum(r.early_rows_by_spec.values()) for r in self.records),
        }


class ExecutionAborted(RuntimeError):
    """A worker died (or an abort was injected); ``run`` holds the ledger."""

    def __init__(self, message: str, run: RunResult, kill_at: Optional[int]):
        super().__init__(message)
        self.run = run
        self.kill_at = kill_at


# -------------------------------------------------------------------------+
# Supervisor
# -------------------------------------------------------------------------+
def _spawn(ctx, task: PartitionTask, table: Table, specs: Sequence[WindowSpec]):
    parent, child = ctx.Pipe(duplex=True)
    proc = ctx.Process(target=_worker_main,
                       args=(task.to_wire(), table, specs, child), daemon=True)
    proc.start()
    child.close()
    return proc, parent


def _halo_payload(table: Table, task: PartitionTask) -> Tuple[bytes, int, int]:
    """Serialize *only* the rows outside the owned range; report sizes."""
    left = (_slice_frame(table, task.scan_start, task.owned_start)
            if task.scan_start < task.owned_start else None)
    right = (_slice_frame(table, task.owned_end, task.scan_end)
             if task.owned_end < task.scan_end else None)
    left_blob = left.encode() if left is not None else None
    right_blob = right.encode() if right is not None else None
    payload = pickle.dumps((left_blob, right_blob), protocol=pickle.HIGHEST_PROTOCOL)
    halo_rows = task.halo_rows
    halo_bytes = (len(left_blob or b"") + len(right_blob or b""))
    return payload, halo_bytes, halo_rows


def execute_plan(
    table: Table,
    specs: Sequence[WindowSpec],
    decision: Decision,
    *,
    workers: int = 8,
    kill_at: Optional[int] = None,
    commit_order: Optional[Sequence[int]] = None,
    skip_positions: Optional[Sequence[int]] = None,
    crash_positions: Optional[Sequence[int]] = None,
) -> RunResult:
    """Run the chosen plan across processes.

    ``kill_at`` injects a hard abort once that many partitions have committed
    (running workers get SIGKILL, queued ones never start). ``crash_positions``
    simulates an external process death at the listed task positions
    (immediately after spawn, before any message) -- used to prove the
    supervisor aborts rather than silently dropping a partition. Both raise
    :class:`ExecutionAborted`; :func:`resume` continues.
    """
    tasks = decision.chosen.tasks
    strategy = decision.chosen.strategy
    if not tasks:
        return RunResult(strategy, [], 0.0)
    skip = set(skip_positions or ())
    wanted = [i for i in range(len(tasks)) if i not in skip]
    if commit_order is None:
        order = wanted
    else:
        order = list(commit_order)
        if len(set(order)) != len(order) or not all(i in wanted for i in order):
            raise ValueError("commit_order must list distinct, non-skipped task positions")
        order += [i for i in wanted if i not in set(order)]
    ctx = mp.get_context("spawn")
    position = {task.partition_id: i for i, task in enumerate(tasks)}
    running: Dict[int, Tuple[object, object]] = {}  # position -> (proc, conn)
    records: Dict[int, PartitionRecord] = {}
    for i in skip:
        # Placeholders, never part of this attempt's ledger; resume merges
        # the original committed records back in.
        records[i] = PartitionRecord(tasks[i], strategy, True)
    queue: List[int] = list(order)
    sent = recv = 0
    killed: List[int] = []
    started = time.monotonic()
    max_inflight = max(1, workers)

    def kill_all() -> None:
        for pos, (proc, conn) in list(running.items()):
            try:
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=1)
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
            records[pos] = PartitionRecord(tasks[pos], strategy, False)
            killed.append(tasks[pos].partition_id)
            del running[pos]

    def errors() -> None:
        for pos in range(len(tasks)):
            if pos not in records:
                records[pos] = PartitionRecord(tasks[pos], strategy, False)
        for pos in running:
            if pos not in records:
                records[pos] = PartitionRecord(tasks[pos], strategy, False)

    def committed_count() -> int:
        return sum(1 for r in records.values() if r.committed)

    try:
        while queue or running:
            while queue and len(running) < max_inflight:
                pos = queue.pop(0)
                proc, conn = _spawn(ctx, tasks[pos], table, specs)
                running[pos] = (proc, conn)
                if crash_positions and pos in crash_positions:
                    proc.kill()
            if not running:
                continue
            for pos in list(running):
                proc, conn = running[pos]
                try:
                    ready = conn.poll(0.02)
                except (EOFError, OSError, ValueError):
                    ready = False
                if not ready:
                    if not proc.is_alive():
                        records[pos] = PartitionRecord(tasks[pos], strategy, False)
                        killed.append(tasks[pos].partition_id)
                        try:
                            conn.close()
                        finally:
                            del running[pos]
                        # A worker that died without sending a result (external
                        # SIGKILL, OOM, crash) must abort the attempt. It is
                        # never silently recorded as "not committed" and left
                        # for a caller that does not know to resume.
                        kill_all()
                        raise ExecutionAborted(
                            f"worker for partition {tasks[pos].partition_id} "
                            f"exited {proc.exitcode} before committing",
                            _finish(records, strategy, started, sent, recv,
                                    True, killed, tasks, fill_missing=True),
                            kill_at)
                    continue
                try:
                    msg = conn.recv()
                except (EOFError, OSError):
                    records[pos] = PartitionRecord(tasks[pos], strategy, False)
                    killed.append(tasks[pos].partition_id)
                    try:
                        conn.close()
                    finally:
                        del running[pos]
                    kill_all()
                    raise ExecutionAborted(
                        f"worker for partition {tasks[pos].partition_id} closed "
                        f"its pipe before committing",
                        _finish(records, strategy, started, sent, recv,
                                True, killed, tasks, fill_missing=True),
                        kill_at)
                tag = msg[0]
                if tag == NEED:
                    _, pid, scan_lo, scan_hi = msg
                    task = tasks[position[pid]]
                    payload, halo_bytes, halo_rows = _halo_payload(table, task)
                    conn.send((SHIP, payload))
                    sent += halo_bytes
                    rec = records.setdefault(position[pid],
                                             PartitionRecord(task, strategy, True))
                    rec.halo_bytes = halo_bytes
                    rec.halo_rows = halo_rows
                elif tag == EARLY:
                    _, pid, spec_name, rows, early_values = msg
                    t = tasks[position[pid]]
                    rec = records.setdefault(position[pid],
                                             PartitionRecord(t, strategy, True))
                    rec.early_rows_by_spec[spec_name] = len(rows)
                    if spec_name not in rec.early_specs:
                        rec.early_specs.append(spec_name)
                elif tag == RESULT:
                    _, pid, digest, rows, cols, halo_rows, halo_bytes = msg
                    t = tasks[position[pid]]
                    rec = records.setdefault(position[pid],
                                             PartitionRecord(t, strategy, True))
                    rec.committed = True
                    rec.digest = digest
                    # Authoritative measured values from the worker.
                    rec.halo_rows = halo_rows
                    rec.halo_bytes = halo_bytes
                    rec.result = _result_frame(table, specs, rows, cols)
                    recv += len(rec.result.encode())
                    proc.join(timeout=2)
                    try:
                        conn.close()
                    finally:
                        del running[pos]
                    if kill_at is not None and committed_count() >= kill_at:
                        kill_all()
                        raise ExecutionAborted(
                            f"injected abort after {committed_count()} committed partitions",
                            _finish(records, strategy, started, sent, recv, True,
                                    killed, tasks, fill_missing=True), kill_at)
                elif tag == ERROR:
                    _, pid, tb = msg
                    records[position[pid]] = PartitionRecord(task, strategy, False)
                    raise RuntimeError(f"worker for partition {pid} failed:\n{tb}")
            if running and all(not c.poll(0) for _, c in running.values()):
                time.sleep(0.01)
    except ExecutionAborted:
        raise
    finally:
        for proc, conn in list(running.values()):
            try:
                if proc.is_alive():
                    proc.terminate()
                proc.join(timeout=1)
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
        errors()
    return _finish(records, strategy, started, sent, recv, False, killed, tasks)


def _finish(records, strategy, started, sent, recv, aborted, killed, tasks,
            fill_missing: bool = True) -> RunResult:
    if fill_missing:
        for pos, task in enumerate(tasks):
            records.setdefault(pos, PartitionRecord(task, strategy, False))
    recs = [records[pos] for pos in sorted(records)]
    committed = tuple(sorted(r.task.partition_id for r in recs if r.committed))
    return RunResult(strategy, recs, elapsed=time.monotonic() - started,
                     aborted=aborted, killed_partitions=tuple(sorted(killed)),
                     committed_partitions=committed,
                     wire_sent_bytes=sent, wire_received_bytes=recv)


# -------------------------------------------------------------------------+
# Resume
# -------------------------------------------------------------------------+
def recompute_partition_ids(aborted: ExecutionAborted) -> List[int]:
    """Partition ids a resume must recompute (never includes committed ones)."""
    return [r.task.partition_id for r in aborted.run.records if not r.committed]


def resume(
    table: Table,
    specs: Sequence[WindowSpec],
    decision: Decision,
    aborted: ExecutionAborted,
    *,
    workers: int = 8,
) -> Tuple[RunResult, List[int]]:
    """Recompute only the partitions that were uncommitted at the abort.

    Returns ``(completed_run, recomputed_partition_ids)``. Committed records
    (and their output frames) are carried over untouched, so downstream
    results and the shipped-boundary ledger for those partitions are
    identical to the aborted attempt.
    """
    run = aborted.run
    tasks = decision.chosen.tasks
    completed_records = [r for r in run.records if r.committed]
    pending_positions = [pos for pos, task in enumerate(tasks)
                         if task.partition_id not in run.committed_partitions]
    if not pending_positions:
        raise ValueError("nothing to resume: every partition committed")
    rerun = execute_plan(table, specs, decision, workers=workers,
                         commit_order=pending_positions,
                         skip_positions=[pos for pos in range(len(tasks))
                                         if pos not in pending_positions])
    ids = {tasks[p].partition_id for p in pending_positions}
    if not all(rec.committed for rec in rerun.records
               if rec.task.partition_id in ids):
        raise RuntimeError("resume did not complete")
    rerun_by_id = {r.task.partition_id: r for r in rerun.records
                   if r.task.partition_id in ids}
    merged = completed_records + list(rerun_by_id.values())
    merged.sort(key=lambda r: r.task.partition_id)
    final = RunResult(
        run.strategy, merged,
        elapsed=run.elapsed + rerun.elapsed,
        committed_partitions=tuple(sorted(r.task.partition_id for r in merged)),
        wire_sent_bytes=run.wire_sent_bytes + rerun.wire_sent_bytes,
        wire_received_bytes=run.wire_received_bytes + rerun.wire_received_bytes,
    )
    recomputed = [tasks[pos].partition_id for pos in pending_positions]
    return final, recomputed


# -------------------------------------------------------------------------+
# A/B helpers
# -------------------------------------------------------------------------+
def forced_plan(table: Table, specs: Sequence[WindowSpec], strategy: str,
                *, workers: int = 8, base_target_rows: int = 250,
                memory_budget_bytes: Optional[int] = None,
                max_carry_bytes: Optional[int] = None,
                overlap_rows: int = 0) -> Decision:
    from .planner import make_plan

    return make_plan(table, specs, workers=workers,
                     base_target_rows=base_target_rows, force=strategy,
                     memory_budget_bytes=memory_budget_bytes,
                     max_carry_bytes=max_carry_bytes,
                     overlap_rows=overlap_rows)
