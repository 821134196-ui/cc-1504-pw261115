"""Deterministic partitioning of a globally ordered table over time.

The segmenter cuts the ``(time, row_id)``-ordered table into consecutive
ranges. Cuts are expressed as *composite keys* (``time``, ``row_id``) rather
than plain times, so a cut can land in the middle of a group of equal
timestamps without losing determinism: partition ``k`` owns
``[lo_key_k, hi_key_k)`` and the union of all partitions is the whole table.

That last point is essential for a window executor. A window anchored on a
row at time ``t`` may look at ``t - 3`` and pick up rows on the other side of
a *time* boundary; because the cut is by ``(time, row_id)`` the boundary buffer
is a contiguous slice in key order, which can be shipped to the neighbour
without copying the entire partition.

The planner can also ask for a cut that is *aligned* to a time: for a given
target split point we can either

* cut inside the run of equal timestamps (compact boundary, but rows with the
  same time straddle the partition and may need carry), or
* move the cut to a key boundary before/after the run so no timestamp is split
  (zero carry at that cut, at the cost of uneven partition sizes).

Both are generated here; selection is the planner's job.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import List, Tuple

from .frames import Frame
from .table import Table

CompositeKey = Tuple[object, object]


@dataclass(frozen=True)
class Segment:
    """One output partition: a half-open ``[lo, hi)`` key range."""

    partition_id: int
    lo: CompositeKey
    hi: CompositeKey
    row_start: int          # index in the globally ordered table
    row_end: int            # exclusive
    aligned: bool           # cut landed on a time-group boundary?

    @property
    def num_rows(self) -> int:
        return self.row_end - self.row_start

    def describe(self) -> dict:
        return {
            "partition": self.partition_id,
            "rows": self.num_rows,
            "row_range": [self.row_start, self.row_end],
            "lo_key": list(self.lo),
            "hi_key": list(self.hi),
            "aligned": self.aligned,
        }


class PartitionPlan:
    """A list of non-overlapping segments covering ``[0, table.num_rows)``."""

    def __init__(self, table: Table, segments: List[Segment], strategy: str):
        self.table = table
        self.segments = segments
        self.strategy = strategy

    def __len__(self) -> int:
        return len(self.segments)

    def __iter__(self):
        return iter(self.segments)

    def segment(self, partition_id: int) -> Segment:
        return self.segments[partition_id]

    def validate(self, allow_overlap: bool = False) -> None:
        if not self.segments:
            return
        table = self.table
        if self.segments[0].row_start != 0:
            raise ValueError("partitions do not start at row 0")
        if self.segments[-1].row_end != table.num_rows:
            raise ValueError("partitions do not cover the whole table")
        for prev, cur in zip(self.segments, self.segments[1:]):
            if allow_overlap:
                # Ordered and touching, but allowed to share boundary rows.
                if cur.row_start > prev.row_end:
                    raise ValueError(f"gap between partitions {prev.partition_id} "
                                     f"and {cur.partition_id}")
                if cur.row_start < prev.row_start:
                    raise ValueError("partitions out of order")
                continue
            if prev.row_end != cur.row_start:
                raise ValueError(f"gap between partitions {prev.partition_id} and {cur.partition_id}")
            # `hi` is the inclusive key of the segment's last row, so `lo` of
            # the next segment must be the very next key in the table.
            if cur.row_start < table.num_rows and (prev.hi >= cur.lo):
                raise ValueError("partition key ranges overlap or are out of order")
        # Re-check the boundary keys against the table contents.
        for seg in self.segments:
            if seg.row_start == seg.row_end:
                continue
            if table.key_at(seg.row_start) != seg.lo:
                raise ValueError(f"partition {seg.partition_id} lo key mismatch")
            if table.key_at(seg.row_end - 1) != seg.hi:
                raise ValueError(f"partition {seg.partition_id} hi key mismatch")

    def duplicate_rows(self) -> int:
        """Rows covered by more than one segment (zero for a clean layout)."""
        covered = set()
        dup = 0
        for seg in self.segments:
            for row in range(seg.row_start, seg.row_end):
                if row in covered:
                    dup += 1
                covered.add(row)
        return dup

    def frame_of(self, segment: Segment) -> Frame:
        return frame_for_segment(self.table, segment)


def frame_for_segment(table: Table, segment: Segment) -> Frame:
    start, end = segment.row_start, segment.row_end
    return Frame(table.schema, {n: table.column(n)[start:end] for n in table.schema.names})


def _time_group_bounds(table: Table, time_value: object) -> Tuple[int, int]:
    """Row range of all rows sharing ``time_value`` (bisect on time column)."""
    times = table.time_values()
    return bisect.bisect_left(times, time_value), bisect.bisect_right(times, time_value)


def _snap_to_time_boundary(table: Table, row_index: int) -> int:
    """Move a cut to the first row whose time differs from ``row_index-1``'s.

    If the cut already sits between two distinct times it is returned unchanged.
    """
    n = table.num_rows
    if row_index <= 0 or row_index >= n:
        return row_index
    times = table.time_values()
    left_t = times[row_index - 1]
    if times[row_index] != left_t:
        return row_index
    _, group_end = _time_group_bounds(table, left_t)
    return group_end


def segment_by_rows(table: Table, target_rows: int, strategy: str = "row_balanced",
                    overlap_rows: int = 0) -> PartitionPlan:
    """Cut every ``target_rows`` rows; cuts may land inside a time group.

    ``overlap_rows > 0`` makes adjacent partitions share that many boundary
    records. Partitions stay ordered by ``(time, row_id)`` but their row ranges
    *overlap* -- exactly the "time-ordered but overlapping" input this engine
    has to handle. The executor deduplicates on output, so a shared row is
    computed twice but emitted once.
    """
    if target_rows <= 0:
        raise ValueError("target_rows must be positive")
    if overlap_rows < 0:
        raise ValueError("overlap_rows must be non-negative")
    n = table.num_rows
    segments: List[Segment] = []
    pid = 0
    start = 0
    while start < n:
        end = min(start + target_rows, n)
        lo = table.key_at(start)
        hi = table.key_at(end - 1)
        aligned = end < n and table.time_values()[end] != table.time_values()[end - 1]
        segments.append(Segment(pid, lo, hi, start, end, aligned))
        pid += 1
        if end >= n:
            break
        # The next partition starts `overlap_rows` before this one ends.
        start = max(end - overlap_rows, start + 1)
        if overlap_rows and start > end - 1:
            start = end - 1
    plan = PartitionPlan(table, segments, strategy)
    plan.validate(allow_overlap=overlap_rows > 0)
    return plan


def segment_by_time(table: Table, target_rows: int, snap: bool = False,
                    strategy: str = "time_balanced") -> PartitionPlan:
    """Cut at time boundaries, keeping time groups whole.

    ``target_rows`` is a hint: we aim for that many rows per partition but a
    cut moves forward to the end of the time group that contains the hint. With
    ``snap=False`` a cut is never retried backwards, so the *first* partition
    after a huge time group can be much larger than the hint -- that is the
    "overlap too wide to fit" stress this partitioning exposes for the
    planner.
    """
    if target_rows <= 0:
        raise ValueError("target_rows must be positive")
    n = table.num_rows
    if n == 0:
        return PartitionPlan(table, [], strategy)
    times = table.time_values()
    segments: List[Segment] = []
    pid = 0
    start = 0
    while start < n:
        hint = min(start + target_rows, n)
        if hint >= n:
            end = n
        else:
            if snap:
                end = _snap_to_time_boundary(table, hint)
                if end <= start:
                    # The group at the hint spans past `start`; extend to its end.
                    end = _time_group_bounds(table, times[start])[1]
            else:
                end = hint
        end = max(end, start + 1)
        lo = table.key_at(start)
        hi = table.key_at(end - 1)
        aligned = end < n and times[end] != times[end - 1]
        segments.append(Segment(pid, lo, hi, start, end, aligned))
        pid += 1
        start = end
    plan = PartitionPlan(table, segments, strategy)
    plan.validate()
    return plan


def recount_partition(table: Table, segment: Segment) -> int:
    """Rows actually in a segment (guard against off-by-one planning)."""
    return segment.row_end - segment.row_start
