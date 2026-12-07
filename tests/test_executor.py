import unittest

from columnar.executor import (ExecutionAborted, execute_plan, forced_plan,
                               recompute_partition_ids, resume)
from columnar.reference import compare_frames, run_reference
from columnar.samples import build_sample
from columnar.windows import WindowSpec


SPECS = [WindowSpec("short", -3, 25, "count"),
         WindowSpec("medium", -4, 120, "mean")]


class ExecutorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = build_sample(800)
        cls.specs = SPECS
        cls.reference = run_reference(cls.table, cls.specs)

    def test_cross_process_matches_single_machine(self):
        decision = forced_plan(self.table, self.specs, "boundary_carry",
                               workers=4, base_target_rows=80)
        run = execute_plan(self.table, self.specs, decision, workers=4)
        self.assertTrue(run.complete)
        result = compare_frames(run.frame(), self.reference, self.specs)
        self.assertTrue(result["match"], result["problems"][:3])
        self.assertEqual(result["rows"], self.table.num_rows)

    def test_repartition_strategy_also_matches(self):
        decision = forced_plan(self.table, self.specs, "repartition",
                               workers=4, base_target_rows=80)
        run = execute_plan(self.table, self.specs, decision, workers=4)
        result = compare_frames(run.frame(), self.reference, self.specs)
        self.assertTrue(result["match"], result["problems"][:3])

    def test_ledger_reports_owned_and_halo_rows(self):
        decision = forced_plan(self.table, self.specs, "boundary_carry",
                               workers=4, base_target_rows=80)
        run = execute_plan(self.table, self.specs, decision, workers=4)
        ledger = run.ledger()
        self.assertEqual(ledger["owned_rows"], self.table.num_rows)
        self.assertGreater(ledger["halo_rows"], 0)
        self.assertGreater(ledger["wire_bytes"]["sent_to_workers"], 0)

    def test_early_rows_are_reported_per_window(self):
        decision = forced_plan(self.table, self.specs, "boundary_carry",
                               workers=4, base_target_rows=80)
        run = execute_plan(self.table, self.specs, decision, workers=4)
        early = run.ledger()["early_rows_by_spec"]
        self.assertIn("short", early)
        self.assertGreater(early["short"], 0)
        # The short window is local for more rows than the wide one: that is
        # what "which windows can finish early" has to reveal.
        self.assertGreater(early["short"], early.get("medium", 0))

    def test_abort_then_resume_recomputes_only_uncommitted(self):
        decision = forced_plan(self.table, self.specs, "boundary_carry",
                               workers=4, base_target_rows=80)
        n_tasks = len(decision.chosen.tasks)
        order = list(range(n_tasks))[::-1]  # commit the tail first
        with self.assertRaises(ExecutionAborted) as caught:
            execute_plan(self.table, self.specs, decision, workers=4,
                         kill_at=3, commit_order=order)
        aborted = caught.exception
        pending = recompute_partition_ids(aborted)
        self.assertNotEqual(pending, list(range(n_tasks)))
        self.assertLessEqual(len(pending), n_tasks)

        final, recomputed = resume(self.table, self.specs, decision, aborted,
                                   workers=4)
        self.assertTrue(final.complete)
        self.assertEqual(sorted(recomputed), sorted(pending))
        # Every previously committed partition is still present, unrecomputed.
        for pid in aborted.run.committed_partitions:
            self.assertNotIn(pid, recomputed)
        result = compare_frames(final.frame(), self.reference, self.specs)
        self.assertTrue(result["match"], result["problems"][:3])

    def test_resume_ships_less_than_a_fresh_run(self):
        decision = forced_plan(self.table, self.specs, "boundary_carry",
                               workers=4, base_target_rows=80)
        with self.assertRaises(ExecutionAborted) as caught:
            execute_plan(self.table, self.specs, decision, workers=4, kill_at=2)
        aborted = caught.exception
        final, _ = resume(self.table, self.specs, decision, aborted, workers=4)
        self.assertGreater(aborted.run.wire_sent_bytes, 0)
        fresh = execute_plan(self.table, self.specs, decision, workers=4)
        # The resume attempt itself ships less than a full run because it
        # skips the already-committed partitions. (The *sum* over both
        # attempts can exceed one clean run -- that is the cost of aborting.)
        resume_bytes = final.wire_sent_bytes - aborted.run.wire_sent_bytes
        self.assertLessEqual(resume_bytes, fresh.wire_sent_bytes)


if __name__ == "__main__":
    unittest.main()
