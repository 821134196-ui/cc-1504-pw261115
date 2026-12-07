"""In-memory table storage with a global ``(time, row_id)`` ordering."""

from __future__ import annotations

from typing import Dict, Iterable, Iterator, List, Optional, Sequence

from .frames import Frame
from .schema import Schema


class Table:
    """Column store whose columns are sorted by the composite key.

    Sorting is *total* because ``row_id`` is unique, so equal timestamps have a
    deterministic order. Every consumer (segmenter, planner, tests) relies on
    that: without it a window that lands on a duplicate-time boundary would
    nondeterministically split identical timestamps across partitions.
    """

    def __init__(self, schema: Schema, columns: Dict[str, Sequence[object]],
                 already_sorted: bool = False):
        missing = set(schema.names) - set(columns)
        extra = set(columns) - set(schema.names)
        if missing or extra:
            raise ValueError(f"column mismatch; missing={sorted(missing)} extra={sorted(extra)}")
        sizes = {len(columns[n]) for n in schema.names}
        if len(sizes) > 1:
            raise ValueError(f"ragged table, column lengths {sorted(sizes)}")
        self.schema = schema
        self._columns: Dict[str, List[object]] = {n: list(columns[n]) for n in schema.names}
        self._nrows = next(iter(sizes)) if sizes else 0
        if not already_sorted:
            self._sort()

    # ---------------------------------------------------------------- sorting
    def _sort(self) -> None:
        tc = self.schema.time_column
        rc = self.schema.row_id_column
        keys = list(zip(self._columns[tc], self._columns[rc]))
        if not keys:
            return
        if all(keys[i] > keys[i - 1] for i in range(1, len(keys))):
            return  # already strictly ordered
        order = sorted(range(len(keys)), key=keys.__getitem__)  # deterministic
        for name in self.schema.names:
            col = self._columns[name]
            self._columns[name] = [col[i] for i in order]

    # ----------------------------------------------------------------- basics
    @property
    def num_rows(self) -> int:
        return self._nrows

    def column(self, name: str) -> List[object]:
        return self._columns[name]

    def time_values(self) -> List[object]:
        return self._columns[self.schema.time_column]

    def row_id_values(self) -> List[object]:
        return self._columns[self.schema.row_id_column]

    def key_at(self, index: int) -> tuple:
        return (self._columns[self.schema.time_column][index],
                self._columns[self.schema.row_id_column][index])

    def time_bounds(self) -> Optional[tuple]:
        if self.num_rows == 0:
            return None
        times = self.time_values()
        return (times[0], times[-1])

    # --------------------------------------------------------------- framing
    def to_frame(self) -> Frame:
        return Frame(self.schema, {n: list(v) for n, v in self._columns.items()})

    def frames(self, rows_per_frame: int) -> Iterator[Frame]:
        """Slice the globally ordered table into consecutive frames.

        The final frame may be short. This is the *rebalance* baseline: every
        record appears in exactly one frame and frames do not overlap.
        """
        if rows_per_frame <= 0:
            raise ValueError("rows_per_frame must be positive")
        for start in range(0, self.num_rows, rows_per_frame):
            end = min(start + rows_per_frame, self.num_rows)
            yield Frame(self.schema, {
                n: v[start:end] for n, v in self._columns.items()
            })

    def frame_count(self, rows_per_frame: int) -> int:
        if self.num_rows == 0:
            return 0
        return (self.num_rows + rows_per_frame - 1) // rows_per_frame

    def project(self, names: Iterable[str]) -> "Table":
        cols = {n: self._columns[n] for n in names}
        return Table(self.schema, cols, already_sorted=True)
