"""Schema descriptors for the columnar engine.

Only what the windowing task needs: a monotonically ordered ``time`` key and a
unique ``row_id`` tie-breaker so that partitions are *deterministic* even when
many records share the same timestamp (as the pathological sample does).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

ColumnKind = str  # "int" | "float" | "str" | "bytes"


@dataclass(frozen=True)
class Column:
    name: str
    kind: ColumnKind

    def __post_init__(self) -> None:
        if self.kind not in ("int", "float", "str", "bytes"):
            raise ValueError(f"unsupported column kind {self.kind!r}")


@dataclass(frozen=True)
class Schema:
    columns: Tuple[Column, ...]
    time_column: str = "time"
    row_id_column: str = "row_id"

    def __post_init__(self) -> None:
        names = [c.name for c in self.columns]
        if len(names) != len(set(names)):
            raise ValueError("duplicate column names in schema")
        if self.time_column not in names:
            raise ValueError("time column missing from schema")
        if self.row_id_column not in names:
            raise ValueError("row_id column missing from schema")
        object.__setattr__(self, "_index", {n: i for i, n in enumerate(names)})

    def index(self, name: str) -> int:
        return self._index[name]  # type: ignore[attr-defined]

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(c.name for c in self.columns)

    @property
    def ncols(self) -> int:
        return len(self.columns)

    def to_dict(self) -> Dict[str, object]:
        return {
            "columns": [(c.name, c.kind) for c in self.columns],
            "time_column": self.time_column,
            "row_id_column": self.row_id_column,
        }
