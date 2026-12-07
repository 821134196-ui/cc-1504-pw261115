import unittest

from columnar.executor import execute_plan, forced_plan
from columnar.reference import compare_frames, run_reference
from columnar.samples import build_sample
from columnar.segments import segment_by_rows
from columnar.windows import WindowSpec


class OverlapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = build_sample(700)
        cls.specs = [WindowSpec("short", -3, 25, "count"),
                     WindowSpec("medium", -4, 120, "mean")]
        cls.reference = run_reference(cls.table, cls.specs)

    def test_overlapping_partitions_carry_more_than_disjoint(self):
        disjoint = forced_plan(self.table, self.specs, "boundary_carry",
                               workers=4, base_target_rows=60)
        overlap = forced_plan(self.table, self.specs, "boundary_carry",
                              workers=4, base_target_rows=60, overlap_rows=15)
        self.assertGreater(overlap.chosen.total_halo_bytes,
                           disjoint.chosen.total_halo_bytes)

    def test_overlapping_partitions_dedupe_output(self):
        decision = forced_plan(self.table, self.specs, "boundary_carry",
                               workers=4, base_target_rows=60, overlap_rows=15)
        run = execute_plan(self.table, self.specs, decision, workers=4)
        # More owned rows were computed than exist (partitions overlap) ...
        ledger = run.ledger()
        self.assertGreater(ledger["owned_rows"], self.table.num_rows)
        # ... but output rows are exactly the table once, in key order.
        result = compare_frames(run.frame(), self.reference, self.specs)
        self.assertTrue(result["match"], result["problems"][:3])
        self.assertEqual(result["rows"], self.table.num_rows)

    def test_wider_overlap_pushes_planner_to_repartition(self):
        plan = segment_by_rows(self.table, 40, overlap_rows=35)
        self.assertEqual(plan.duplicate_rows(), 35 * (len(plan.segments) - 1))
        # With heavy overlap the carry plan's boundary volume grows; the
        # planner should still produce a feasible shape.
        from columnar.planner import make_plan
        decision = make_plan(self.table, self.specs, workers=4,
                             base_target_rows=40, overlap_rows=35)
        self.assertTrue(decision.chosen.feasible)


if __name__ == "__main__":
    unittest.main()
