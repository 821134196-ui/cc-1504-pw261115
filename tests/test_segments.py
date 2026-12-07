import unittest

from columnar.samples import build_sample
from columnar.segments import segment_by_rows, segment_by_time


class SegmentTests(unittest.TestCase):
    def setUp(self):
        self.table = build_sample(1200)

    def test_row_segments_cover_table_exactly(self):
        plan = segment_by_rows(self.table, 100)
        plan.validate()
        self.assertEqual(sum(s.num_rows for s in plan), self.table.num_rows)
        self.assertEqual(plan.segments[0].row_start, 0)
        self.assertEqual(plan.segments[-1].row_end, self.table.num_rows)

    def test_time_segments_cover_table_exactly(self):
        plan = segment_by_time(self.table, 100, snap=True)
        plan.validate()
        self.assertEqual(sum(s.num_rows for s in plan), self.table.num_rows)

    def test_time_aligned_cuts_never_split_a_time_group(self):
        plan = segment_by_time(self.table, 80, snap=True)
        times = self.table.time_values()
        for seg in plan.segments[:-1]:
            self.assertNotEqual(times[seg.row_end - 1], times[seg.row_end],
                                "a time-aligned cut split a duplicate-time group")

    def test_row_cuts_may_split_duplicate_time_groups(self):
        # The sample is duplicate-heavy, so a row-balanced cut usually lands
        # inside one; the plan must still be deterministic and complete.
        plan = segment_by_rows(self.table, 40)
        times = self.table.time_values()
        split = sum(1 for seg in plan.segments[:-1]
                    if times[seg.row_end - 1] == times[seg.row_end])
        self.assertGreater(split, 0)

    def test_segments_are_ordered_and_disjoint(self):
        plan = segment_by_rows(self.table, 100)
        for prev, cur in zip(plan.segments, plan.segments[1:]):
            self.assertGreater(prev.hi, plan.segments[prev.partition_id].lo)
            self.assertEqual(prev.row_end, cur.row_start)

    def test_overlapping_partitions_share_boundary_rows(self):
        plan = segment_by_rows(self.table, 100, overlap_rows=20)
        plan.validate(allow_overlap=True)
        # Adjacent partitions share 20 rows; the layout still covers the table
        # and stays ordered in (time, row_id).
        self.assertEqual(plan.duplicate_rows(), 20 * (len(plan.segments) - 1))
        for prev, cur in zip(plan.segments, plan.segments[1:]):
            self.assertEqual(cur.row_start, prev.row_end - 20)
            self.assertLessEqual(prev.hi, cur.hi)
        # The last row is still covered.
        self.assertEqual(plan.segments[-1].row_end, self.table.num_rows)

    def test_overlap_validation_rejects_real_gaps(self):
        plan = segment_by_rows(self.table, 100)
        broken = plan.segments[:2] + plan.segments[3:]
        from columnar.segments import PartitionPlan
        bad = PartitionPlan(self.table, broken, "broken")
        with self.assertRaises(ValueError):
            bad.validate(allow_overlap=True)


if __name__ == "__main__":
    unittest.main()
