import unittest

from columnar.executor import execute_plan, forced_plan
from columnar.planner import make_plan
from columnar.reference import compare_frames, run_reference
from columnar.samples import build_sample
from columnar.windows import WindowSpec


class StrategyComparisonTests(unittest.TestCase):
    """The dense/wide case must make the planner switch strategy, and the
    measured cross-process read volume must reflect that switch."""

    @classmethod
    def setUpClass(cls):
        # Dense time domain: ~one partition of rows per ~7 time units, with a
        # window wider than many partitions.
        cls.table = build_sample(1600, span=120)
        cls.specs = [WindowSpec("wide", -40, 40, "count")]
        cls.reference = run_reference(cls.table, cls.specs)

    def test_planner_switches_to_repartition(self):
        decision = make_plan(self.table, self.specs, workers=4,
                             base_target_rows=80)
        self.assertEqual(decision.chosen.strategy, "repartition")

    def test_repartition_ships_fewer_bytes_than_boundary_carry(self):
        auto = make_plan(self.table, self.specs, workers=4, base_target_rows=80)
        auto_run = execute_plan(self.table, self.specs, auto, workers=4)
        carry = forced_plan(self.table, self.specs, "boundary_carry",
                            workers=4, base_target_rows=80)
        carry_run = execute_plan(self.table, self.specs, carry, workers=4)

        auto_match = compare_frames(auto_run.frame(), self.reference, self.specs)
        carry_match = compare_frames(carry_run.frame(), self.reference, self.specs)
        self.assertTrue(auto_match["match"])
        self.assertTrue(carry_match["match"])
        self.assertLess(auto_run.wire_sent_bytes, carry_run.wire_sent_bytes)

    def test_boundary_carry_is_flagged_over_budget_when_forced(self):
        carry = forced_plan(self.table, self.specs, "boundary_carry",
                            workers=4, base_target_rows=80)
        self.assertFalse(carry.chosen.feasible)
        self.assertIn("carry budget", carry.chosen.reason)

    def test_repartition_peak_task_under_budget(self):
        decision = make_plan(self.table, self.specs, workers=4,
                             base_target_rows=80)
        self.assertLessEqual(decision.chosen.peak_task_bytes,
                             decision.budgets["memory_budget_bytes"])


if __name__ == "__main__":
    unittest.main()
