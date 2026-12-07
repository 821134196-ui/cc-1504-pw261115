import unittest

from columnar.executor import forced_plan
from columnar.planner import PlanInfeasible, early_completion_report, make_plan
from columnar.samples import build_sample
from columnar.windows import WindowSpec


def sample_specs():
    return [WindowSpec("short", -3, 25, "count"),
            WindowSpec("medium", -4, 120, "sum"),
            WindowSpec("long", -5, 600, "max")]


class PlannerTests(unittest.TestCase):
    def test_narrow_windows_prefer_boundary_carry(self):
        table = build_sample(1200)
        specs = [WindowSpec("short", -3, 25, "count"),
                 WindowSpec("medium", -4, 120, "mean")]
        decision = make_plan(table, specs, workers=4, base_target_rows=100)
        self.assertEqual(decision.chosen.strategy, "boundary_carry")
        self.assertTrue(decision.chosen.feasible)

    def test_wide_windows_on_dense_data_force_repartition(self):
        # One time unit holds ~an entire partition, and the window covers the
        # whole domain, so carrying boundaries is as expensive as the table.
        table = build_sample(4000, span=120)
        specs = [WindowSpec("wide", -120, 120, "count")]
        decision = make_plan(table, specs, workers=8, base_target_rows=100)
        self.assertEqual(decision.chosen.strategy, "repartition")
        # Every carried-boundary candidate must have been ruled infeasible.
        carries = [c for c in decision.candidates if c.strategy == "boundary_carry"]
        self.assertTrue(carries and all(not c.feasible for c in carries))

    def test_all_infeasible_raises(self):
        table = build_sample(500, span=4)
        specs = [WindowSpec("wide", -4, 4, "count")]
        with self.assertRaises(PlanInfeasible):
            make_plan(table, specs, workers=2, base_target_rows=500,
                      memory_budget_bytes=1, max_carry_bytes=1)

    def test_forced_strategy_is_respected(self):
        table = build_sample(1200)
        specs = [WindowSpec("short", -3, 25, "count")]
        carry = forced_plan(table, specs, "boundary_carry", workers=4, base_target_rows=100)
        repart = forced_plan(table, specs, "repartition", workers=4, base_target_rows=100)
        self.assertEqual(carry.chosen.strategy, "boundary_carry")
        self.assertEqual(repart.chosen.strategy, "repartition")

    def test_tasks_cover_owned_rows_exactly_once(self):
        table = build_sample(1200)
        decision = make_plan(table, sample_specs(), workers=4, base_target_rows=100)
        covered = []
        for task in decision.chosen.tasks:
            covered.extend(range(task.owned_start, task.owned_end))
        self.assertEqual(covered, list(range(table.num_rows)))

    def test_scan_range_covers_every_window(self):
        table = build_sample(1200)
        specs = sample_specs()
        decision = make_plan(table, specs, workers=4, base_target_rows=100)
        times = table.time_values()
        import bisect
        for task in decision.chosen.tasks:
            for row in range(task.owned_start, task.owned_end):
                t = times[row]
                for spec in specs:
                    lo = bisect.bisect_left(times, t + spec.start)
                    hi = spec.upper_index(times, t + spec.end)
                    self.assertGreaterEqual(lo, task.scan_start)
                    self.assertLessEqual(hi, task.scan_end)

    def test_early_completion_report_tracks_short_window(self):
        table = build_sample(1200)
        specs = [WindowSpec("short", -3, 25, "count"),
                 WindowSpec("medium", -4, 120, "mean")]
        decision = make_plan(table, specs, workers=4, base_target_rows=100)
        report = early_completion_report(decision)
        short = report["windows"]["short"]
        medium = report["windows"]["medium"]
        self.assertGreater(short["local_rows"], medium["local_rows"])
        self.assertFalse(short["completes_early"])
        self.assertFalse(medium["completes_early"])

    def test_peak_task_fits_memory_budget(self):
        table = build_sample(1200)
        decision = make_plan(table, [WindowSpec("s", -3, 25, "count")],
                             workers=4, base_target_rows=100)
        for cand in decision.candidates:
            self.assertLessEqual(cand.peak_task_bytes,
                                 decision.budgets["memory_budget_bytes"])


if __name__ == "__main__":
    unittest.main()
