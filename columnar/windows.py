"""Time-range windows anchored on each record.

Semantics (offsets are relative to the anchor row's ``time``):

``inclusive``
    rows with ``T in [t + start, t + end]``  (both bounds closed)
``half_open``
    rows with ``T in [t + start, t + end)``  (lower closed, upper open)

``start <= 0 <= end`` is required so the anchor row is always part of its own
window. Bounds are *time values*, never row indices: a window at a
duplicate-time boundary therefore picks up every row sharing that timestamp,
wherever it lives. That is the invariant the partitioner and the boundary
carry have to honour.

The kernel is columnar: for ``count``/``sum``/``mean`` it bisects each anchor
once per spec and answers from prefix sums; ``min``/``max`` use a sparse table
so a 600-unit window costs O(1) per anchor instead of O(window rows).
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .frames import Frame

VALID_AGGS = ("count", "sum", "mean", "min", "max")
VALID_MODES = ("inclusive", "half_open")


@dataclass(frozen=True)
class WindowSpec:
    name: str
    start: int
    end: int
    agg: str
    value_column: str = "value"
    mode: str = "inclusive"

    def __post_init__(self) -> None:
        if self.agg not in VALID_AGGS:
            raise ValueError(f"unknown aggregate {self.agg!r}")
        if self.mode not in VALID_MODES:
            raise ValueError(f"unknown window mode {self.mode!r}")
        if self.start > 0 or self.end < 0:
            raise ValueError("window must contain the anchor offset 0")
        if self.start > self.end:
            raise ValueError("window start must not exceed end")
        if not self.name:
            raise ValueError("window name must be non-empty")

    @property
    def result_column(self) -> str:
        return f"{self.name}_{self.agg}"

    @property
    def span(self) -> int:
        """Width in time units (inclusive width; half-open has one less)."""
        return self.end - self.start

    def needs_value(self) -> bool:
        return self.agg != "count"

    def upper_index(self, times: Sequence[object], upper_time: object) -> int:
        """Exclusive index past the window's upper bound."""
        if self.mode == "inclusive":
            return bisect.bisect_right(times, upper_time)
        return bisect.bisect_left(times, upper_time)


def union_bounds(specs: Iterable[WindowSpec]) -> Tuple[int, int]:
    """Most-negative start and most-positive end across ``specs``."""
    specs = list(specs)
    if not specs:
        raise ValueError("at least one window spec is required")
    return (min(s.start for s in specs), max(s.end for s in specs))


# -------------------------------------------------------------------------+
# Aggregation helpers
# -------------------------------------------------------------------------+
class _SparseTable:
    """Range min/max in O(1) after O(n log n) build."""

    __slots__ = ("_levels", "_n", "_op")

    def __init__(self, values: Sequence[float], op):
        self._op = op
        n = len(values)
        self._n = n
        levels: List[List[float]] = [list(values)]
        step = 1
        while step * 2 <= n:
            prev = levels[-1]
            half = step
            cur = [
                op(prev[i], prev[i + half]) if i + half < len(prev) else prev[i]
                for i in range(max(0, len(prev) - half))
            ]
            levels.append(cur)
            step *= 2
        self._levels = levels

    def query(self, lo: int, hi: int) -> Optional[float]:
        """op over half-open ``[lo, hi)``; ``None`` for an empty range."""
        if lo >= hi:
            return None
        length = hi - lo
        level = length.bit_length() - 1
        step = 1 << level
        row = self._levels[level]
        return self._op(row[lo], row[hi - step])


class _Prefix:
    """Prefix sums for float columns (``cum[i]`` = sum of ``[0, i)``).

    Exact, *slice-invariant* summation matters here: the same window may be
    evaluated on a whole table or on a partition that starts mid-table. Floating
    prefix sums would round differently depending on where the slice starts,
    which would make "recompute after abort" differ from "single-machine result"
    in the last bits. When every value is a multiple of ``1/SCALE`` (the shared
    sample uses 1e-6 precision) we accumulate scaled integers, so any slice
    yields the exact same answer. Otherwise we fall back to float and flag it.
    """

    __slots__ = ("_cum", "_scale", "exact")

    SCALE = 1_000_000

    def __init__(self, values: Sequence[float]):
        scaled: List[int] = []
        exact = True
        for v in values:
            s = float(v) * self.SCALE
            r = round(s)
            if abs(s - r) > 0.5:
                exact = False
                break
            scaled.append(int(r))
        if exact:
            self._scale = self.SCALE
            self.exact = True
            cum = [0]
            total = 0
            for s in scaled:
                total += s
                cum.append(total)
            self._cum = cum
        else:
            self._scale = 1
            self.exact = False
            cum = [0.0]
            total = 0.0
            for v in values:
                total += float(v)
                cum.append(total)
            self._cum = cum

    def query(self, lo: int, hi: int) -> float:
        if lo >= hi:
            return 0.0
        diff = self._cum[hi] - self._cum[lo]
        if self.exact:
            return diff / self._scale
        return diff


class WindowKernel:
    """Answers window queries for a frame; target rows are optional.

    ``target_offsets`` are positions inside the frame for which results are
    wanted (owned rows). Boundary rows exist only to satisfy windows and do
    not get output, which is what lets the executor ship a neighbour buffer
    without emitting duplicates.
    """

    def __init__(self, frame: Frame, specs: Sequence[WindowSpec]):
        self.frame = frame
        self.specs = list(specs)
        self.times = frame.time_values()
        self._prefix: Dict[str, _Prefix] = {}
        self._minmax: Dict[Tuple[str, str], _SparseTable] = {}
        for spec in self.specs:
            if not spec.needs_value():
                continue
            col = spec.value_column
            if col not in frame.columns:
                raise ValueError(f"window {spec.name!r} wants missing column {col!r}")
            if spec.agg in ("sum", "mean") and col not in self._prefix:
                self._prefix[col] = _Prefix(frame.columns[col])
            if spec.agg in ("min", "max"):
                key = (col, spec.agg)
                if key not in self._minmax:
                    op = min if spec.agg == "min" else max
                    self._minmax[key] = _SparseTable(frame.columns[col], op)

    def bounds_for(self, spec: WindowSpec, anchor_offset: int) -> Tuple[int, int]:
        t = self.times[anchor_offset]
        lo = bisect.bisect_left(self.times, t + spec.start)
        hi = spec.upper_index(self.times, t + spec.end)
        return lo, hi

    def compute(self, target_offsets: Optional[Sequence[int]] = None) -> Dict[str, List[object]]:
        if target_offsets is None:
            target_offsets = range(self.frame.num_rows)
        n = len(target_offsets)
        out: Dict[str, List[object]] = {
            spec.result_column: [None] * n for spec in self.specs
        }
        for spec in self.specs:
            col = out[spec.result_column]
            for out_i, anchor in enumerate(target_offsets):
                lo, hi = self.bounds_for(spec, anchor)
                if spec.agg == "count":
                    col[out_i] = hi - lo
                elif spec.agg == "sum":
                    col[out_i] = self._prefix[spec.value_column].query(lo, hi)
                elif spec.agg == "mean":
                    count = hi - lo
                    col[out_i] = (self._prefix[spec.value_column].query(lo, hi) / count
                                  if count else None)
                elif spec.agg == "min":
                    col[out_i] = self._minmax[(spec.value_column, "min")].query(lo, hi)
                elif spec.agg == "max":
                    col[out_i] = self._minmax[(spec.value_column, "max")].query(lo, hi)
        return out


def compute_frame(frame: Frame, specs: Sequence[WindowSpec],
                  target_offsets: Optional[Sequence[int]] = None) -> Dict[str, List[object]]:
    return WindowKernel(frame, specs).compute(target_offsets)


def result_schema(schema, specs: Sequence[WindowSpec]):
    """Base schema extended with one column per window result.

    Output frames therefore carry a *superset* schema; a ``Frame`` built with
    it still satisfies the strict column match, and transport round-trips.
    """
    from .schema import Column, Schema

    names = set(schema.names)
    extra = []
    for spec in specs:
        if spec.result_column in names:
            raise ValueError(f"result column {spec.result_column!r} collides with input")
        names.add(spec.result_column)
        kind = "int" if spec.agg == "count" else "float"
        extra.append(Column(spec.result_column, kind))
    return Schema(tuple(schema.columns) + tuple(extra),
                  time_column=schema.time_column, row_id_column=schema.row_id_column)


def compute_table(table, specs: Sequence[WindowSpec]) -> Frame:
    """Single-machine reference: all rows of a globally ordered table."""
    frame = table.to_frame()
    cols = compute_frame(frame, specs)
    out_schema = result_schema(frame.schema, specs)
    base = {name: frame.columns[name] for name in frame.schema.names}
    return Frame(out_schema, {**base, **cols})


def early_complete_targets(
    times: Sequence[object],
    owned_start: int,
    owned_end: int,
    specs: Sequence[WindowSpec],
) -> Dict[str, List[int]]:
    """Rows whose *every* window is answerable from owned rows alone.

    Returns per-spec lists of frame offsets relative to ``owned_start`` plus a
    special ``"__all__"`` key for rows where all specs are local. Used by the
    executor to announce early completions before neighbour data arrives.
    """
    per_spec: Dict[str, List[int]] = {spec.name: [] for spec in specs}
    all_local: List[int] = []
    for offset in range(owned_start, owned_end):
        t = times[offset]
        is_all = True
        for spec in specs:
            lo = bisect.bisect_left(times, t + spec.start)
            hi = spec.upper_index(times, t + spec.end)
            local = lo >= owned_start and hi <= owned_end
            if local:
                per_spec[spec.name].append(offset - owned_start)
            else:
                is_all = False
        if is_all:
            all_local.append(offset - owned_start)
    per_spec["__all__"] = all_local
    return per_spec
