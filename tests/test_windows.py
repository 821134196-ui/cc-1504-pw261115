import bisect
import random
import unittest

from columnar.schema import Column, Schema
from columnar.table import Table
from columnar.windows import (WindowSpec, compute_frame, compute_table, result_schema,
                              early_complete_targets)

SCHEMA = Schema((Column("time", "int"), Column("row_id", "int"),
                 Column("value", "float")), "time", "row_id")


def brute(times, values, anchor, spec):
    lo = anchor + spec.start
    hi = anchor + spec.end
    if spec.mode == "inclusive":
        selected = [values[i] for i, t in enumerate(times) if lo <= t <= hi]
    else:
        selected = [values[i] for i, t in enumerate(times) if lo <= t < hi]
    if spec.agg == "count":
        return len(selected)
    if not selected:
        return None
    if spec.agg == "sum":
        return sum(selected)
    if spec.agg == "mean":
        return sum(selected) / len(selected)
    if spec.agg == "min":
        return min(selected)
    if spec.agg == "max":
        return max(selected)
    raise AssertionError(spec.agg)


class WindowKernelTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(7)
        times = [int(rng.triangular(0, 50, 15)) for _ in range(300)]
        self.table = Table(SCHEMA, {"time": times,
                                    "row_id": list(range(300)),
                                    "value": [round(rng.gauss(10, 2), 6)
                                              for _ in range(300)]})
        self.times = self.table.time_values()
        self.values = self.table.column("value")

    def test_aggregates_match_brute_force(self):
        specs = [
            WindowSpec("c", -5, 10, "count", mode="inclusive"),
            WindowSpec("s", -5, 10, "sum", mode="inclusive"),
            WindowSpec("m", -5, 10, "mean", mode="inclusive"),
            WindowSpec("mn", -20, 20, "min", mode="inclusive"),
            WindowSpec("mx", -20, 20, "max", mode="inclusive"),
            WindowSpec("h", 0, 10, "count", mode="half_open"),
        ]
        result = compute_table(self.table, specs)
        for i in (0, 1, 5, 100, 299):
            anchor = self.times[i]
            for spec in specs:
                expected = brute(self.times, self.values, anchor, spec)
                actual = result.columns[spec.result_column][i]
                if expected is None:
                    self.assertIsNone(actual)
                elif spec.agg in ("sum", "mean"):
                    self.assertAlmostEqual(float(actual), expected, places=5)
                else:
                    self.assertEqual(actual, expected)

    def test_duplicate_time_group_is_inclusive(self):
        # Five rows share time=10; all must be counted at the anchor row.
        table = Table(SCHEMA, {"time": [10] * 5 + [20, 20],
                               "row_id": list(range(7)),
                               "value": [1.0] * 7})
        result = compute_table(table, [WindowSpec("c", 0, 0, "count")])
        counts = result.columns["c_count"]
        self.assertEqual(counts[:5], [5] * 5)
        self.assertEqual(counts[5:], [2, 2])

    def test_slice_with_halo_matches_whole_table(self):
        """A partition's scan slice, with a halo, reproduces the table result.

        Slicing *without* the halo is expected to be wrong at the edges --
        that is precisely why the executor ships boundary rows.
        """
        specs = [WindowSpec("s", -5, 10, "sum"), WindowSpec("c", -5, 10, "count")]
        whole = compute_table(self.table, specs)
        frame = self.table.to_frame()
        n = frame.num_rows
        for a, b in ((0, 40), (40, 120), (120, n - 3)):
            lo = bisect.bisect_left(self.times, self.times[a] - 5)
            hi = bisect.bisect_right(self.times, self.times[b - 1] + 10)
            sub = frame.slice(lo, hi)
            offsets = [i - lo for i in range(a, b)]
            cols = compute_frame(sub, specs, offsets)
            for j, spec in enumerate(specs):
                self.assertEqual(cols[spec.result_column],
                                 whole.columns[spec.result_column][a:b])

    def test_result_schema_extends_base(self):
        specs = [WindowSpec("c", 0, 1, "count"), WindowSpec("m", 0, 1, "mean")]
        schema = result_schema(SCHEMA, specs)
        self.assertEqual(set(schema.names), set(SCHEMA.names) | {"c_count", "m_mean"})

    def test_early_complete_targets(self):
        specs = [WindowSpec("c", -3, 3, "count")]
        early = early_complete_targets(self.times, 100, 200, specs)
        # Rows strictly inside [100,200) at least 3 time units from each edge.
        for offset in early["__all__"]:
            t = self.times[100 + offset]
            lo = bisect.bisect_left(self.times, t - 3)
            hi = bisect.bisect_right(self.times, t + 3)
            self.assertTrue(100 <= lo and hi <= 200)


class WindowValidationTests(unittest.TestCase):
    def test_rejects_window_not_containing_anchor(self):
        with self.assertRaises(ValueError):
            WindowSpec("bad", 1, 5, "count")

    def test_rejects_unknown_mode(self):
        with self.assertRaises(ValueError):
            WindowSpec("bad", -1, 1, "count", mode="closed")


if __name__ == "__main__":
    unittest.main()
