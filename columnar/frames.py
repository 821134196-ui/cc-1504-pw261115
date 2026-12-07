"""Columnar batches ("frames") and their transport encoding.

A frame is a set of equally-sized Python lists, one per column. Rows inside a
frame are stored in ascending ``(time, row_id)`` order; the segmenter guarantees
that invariant globally by only slicing a globally sorted table.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .schema import Schema

# Frame wire format returned by :meth:`Frame.encode`. The leading byte is a
# version tag so a future change cannot silently mis-parse an old frame.
_WIRE_MAGIC = b"CF1"


@dataclass
class Frame:
    schema: Schema
    columns: Dict[str, List[object]]

    def __post_init__(self) -> None:
        ncols = len(self.columns)
        if ncols != self.schema.ncols:
            raise ValueError(f"frame has {ncols} columns, schema wants {self.schema.ncols}")
        sizes = {len(v) for v in self.columns.values()}
        if len(sizes) > 1:
            raise ValueError(f"ragged frame, column lengths {sorted(sizes)}")
        if not self.columns:
            self._nrows = 0
        else:
            self._nrows = next(iter(sizes))

    # ------------------------------------------------------------------ basic
    @property
    def num_rows(self) -> int:
        return self._nrows

    def time_values(self) -> List[object]:
        return self.columns[self.schema.time_column]

    def row_id_values(self) -> List[object]:
        return self.columns[self.schema.row_id_column]

    def first(self) -> Optional[Tuple[object, object]]:
        if self.num_rows == 0:
            return None
        return (self.time_values()[0], self.row_id_values()[0])

    def last(self) -> Optional[Tuple[object, object]]:
        if self.num_rows == 0:
            return None
        return (self.time_values()[-1], self.row_id_values()[-1])

    def key_bounds(self) -> Optional[Tuple[Tuple[object, object], Tuple[object, object]]]:
        """Inclusive ``(first, last)`` composite keys, or ``None`` if empty."""
        if self.num_rows == 0:
            return None
        return (self.first(), self.last())  # type: ignore[return-value]

    def validate_sorted(self) -> None:
        times = self.time_values()
        ids = self.row_id_values()
        for i in range(1, len(times)):
            if (times[i], ids[i]) <= (times[i - 1], ids[i - 1]):
                raise ValueError(f"frame not strictly ordered at row {i}: "
                                 f"{(times[i], ids[i])} follows {(times[i-1], ids[i-1])}")

    # --------------------------------------------------------------- slicing
    def slice(self, start: int, end: int) -> "Frame":
        if not (0 <= start <= end <= self.num_rows):
            raise ValueError(f"bad frame slice [{start}:{end}] of {self.num_rows}")
        return Frame(self.schema, {n: v[start:end] for n, v in self.columns.items()})

    def take_indices(self, indices: Sequence[int]) -> "Frame":
        return Frame(self.schema, {n: [v[i] for i in indices] for n, v in self.columns.items()})

    def concat(self, others: Iterable["Frame"]) -> "Frame":
        parts = [self, *others]
        for part in parts:
            if part.schema != self.schema:
                raise ValueError("cannot concatenate frames with different schemas")
        return Frame(self.schema, {
            n: [x for p in parts for x in p.columns[n]] for n in self.schema.names
        })

    # ------------------------------------------------------------- transport
    def encode(self) -> bytes:
        """Columnar, frame-local wire encoding used for cross-process transfer."""
        payload = {
            "schema": self.schema.to_dict(),
            "columns": list(self.columns.items()),  # keep column order explicit
            "nrows": self.num_rows,
        }
        return _WIRE_MAGIC + pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def decode(cls, blob: bytes) -> "Frame":
        if not blob.startswith(_WIRE_MAGIC):
            raise ValueError("not a CF1 frame")
        payload = pickle.loads(blob[len(_WIRE_MAGIC):])
        return cls(_schema_from_dict(payload["schema"]), dict(payload["columns"]))

    # ---------------------------------------------------------------- digest
    def digest(self) -> str:
        """Stable per-frame content hash used to verify replay results."""
        import hashlib

        h = hashlib.sha256()
        for name in self.schema.names:
            h.update(name.encode())
            for value in self.columns[name]:
                h.update(repr(value).encode())
                h.update(b"\x1f")
        return h.hexdigest()


def _schema_from_dict(data: Dict[str, object]) -> Schema:
    from .schema import Column

    return Schema(
        tuple(Column(name, kind) for name, kind in data["columns"]),  # type: ignore[index]
        time_column=data["time_column"],  # type: ignore[arg-type]
        row_id_column=data["row_id_column"],  # type: ignore[arg-type]
    )
