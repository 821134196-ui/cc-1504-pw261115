"""Single-machine reference execution and result comparison.

The reference computes every window over the whole globally ordered table in
one pass. It defines the ground truth the partitioned executor must match:
same rows, same order, same values (exactly, thanks to the integer-prefix
kernel), plus per-window diagnostics that make a mismatch localisable.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from .frames import Frame
from .table import Table
from .windows import WindowSpec, compute_table


def run_reference(table: Table, specs: Sequence[WindowSpec]) -> Frame:
    return compute_table(table, specs)


def compare_frames(actual: Frame, reference: Frame,
                   specs: Sequence[WindowSpec], *, tolerance: float = 0.0) -> dict:
    """Compare two output frames row-for-row.

    ``tolerance`` is for the (rare) non-exact float-summation fallback; the
    shared sample always compares with ``0.0`` (bit-identical integers scaled
    back to floats).
    """
    names = [s.result_column for s in specs]
    problems: List[dict] = []
    if actual.num_rows != reference.num_rows:
        problems.append({"kind": "row_count", "actual": actual.num_rows,
                         "expected": reference.num_rows})
    aid = actual.row_id_values()
    rid = reference.row_id_values()
    if aid != rid:
        first = next((i for i, (x, y) in enumerate(zip(aid, rid)) if x != y), min(len(aid), len(rid)))
        problems.append({"kind": "row_order", "first_diff": first,
                         "actual_row_id": aid[first] if first < len(aid) else None,
                         "expected_row_id": rid[first] if first < len(rid) else None})
    checked = 0
    for i in range(min(actual.num_rows, reference.num_rows)):
        for name in names:
            a = actual.columns[name][i]
            r = reference.columns[name][i]
            if a is None and r is None:
                continue
            if a is None or r is None or abs(float(a) - float(r)) > tolerance:
                if len(problems) < 32:
                    problems.append({"kind": "value", "row_id": aid[i],
                                     "column": name, "actual": a, "expected": r})
                continue
            checked += 1
    return {
        "match": not problems,
        "rows": actual.num_rows,
        "columns": names,
        "values_checked": checked,
        "problems": problems,
    }


def per_row_report(frame: Frame, specs: Sequence[WindowSpec]) -> Dict[str, dict]:
    """Per-window aggregates for the result frame (for reports/demos)."""
    report: Dict[str, dict] = {}
    for spec in specs:
        col = frame.columns[spec.result_column]
        values = [v for v in col if v is not None]
        report[spec.name] = {
            "rows": frame.num_rows,
            "non_null": len(values),
            "total": sum(values) if values else 0,
            "min": min(values) if values else None,
            "max": max(values) if values else None,
        }
    return report
