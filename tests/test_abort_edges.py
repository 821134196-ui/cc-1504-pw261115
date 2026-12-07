import unittest

from columnar.executor import (ExecutionAborted, execute_plan, forced_plan,
                               recompute_partition_ids, resume)
from columnar.reference import compare_frames, run_reference
from columnar.samples import build_sample
from columnar.windows import WindowSpec


class AbortEdgeTests(unittest.TestCase):
    """Abort must not depend on *when* the kill lands relative to a halo."""

    @classmethod
    def setUpClass(cls):
        cls.table = build_sample(600)
        cls.specs = [WindowSpec("medium", -4, 120, "mean")]
        cls.reference = run_reference(cls.table, cls.specs)

    def _run_with_kill(self, kill_at):
        decision = forced_plan(self.table, self.specs, "boundary_carry",
                               workers=4, base_target_rows=60)
        with self.assertRaises(ExecutionAborted) as caught:
            # Reverse order so the killed workers are not the first ones.
            execute_plan(self.table, self.specs, decision, workers=4,
                         kill_at=kill_at,
                         commit_order=list(range(len(decision.chosen.tasks)))[::-1])
        return decision, caught.exception

    def test_abort_at_every_commit_point(self):
        n = len(forced_plan(self.table, self.specs, "boundary_carry",
                            workers=4, base_target_rows=60).chosen.tasks)
        for kill_at in range(1, n):
            with self.subTest(kill_at=kill_at):
                decision, aborted = self._run_with_kill(kill_at)
                pending = recompute_partition_ids(aborted)
                self.assertEqual(len(pending), n - len(aborted.run.committed_partitions))
                final, recomputed = resume(self.table, self.specs, decision,
                                           aborted, workers=4)
                self.assertTrue(final.complete)
                self.assertEqual(sorted(recomputed), sorted(pending))
                result = compare_frames(final.frame(), self.reference, self.specs)
                self.assertTrue(result["match"], result["problems"][:3])

    def test_external_worker_death_aborts_without_injected_kill(self):
        decision = forced_plan(self.table, self.specs, "boundary_carry",
                               workers=4, base_target_rows=60)
        with self.assertRaises(ExecutionAborted) as caught:
            execute_plan(self.table, self.specs, decision, workers=4,
                         crash_positions=[1])
        aborted = caught.exception
        self.assertIn(decision.chosen.tasks[1].partition_id,
                      aborted.run.killed_partitions)
        pending = recompute_partition_ids(aborted)
        self.assertIn(decision.chosen.tasks[1].partition_id, pending)
        final, recomputed = resume(self.table, self.specs, decision, aborted,
                                   workers=4)
        self.assertTrue(final.complete)
        result = compare_frames(final.frame(), self.reference, self.specs)
        self.assertTrue(result["match"], result["problems"][:3])

    def test_aborted_ledger_marks_unshipped_partitions_uncommitted(self):
        decision, aborted = self._run_with_kill(2)
        ledger = aborted.run.ledger()
        self.assertTrue(ledger["aborted"])
        uncommitted = [p for p in ledger["partitions"] if not p["committed"]]
        self.assertTrue(uncommitted)
        for entry in uncommitted:
            self.assertIsNone(entry.get("halo_rows") or None)
        # Killed partitions are reported by id, and are a subset of uncommitted.
        uncommitted_ids = {p["partition"] for p in uncommitted}
        self.assertEqual(set(ledger["killed"]) & uncommitted_ids,
                         set(ledger["killed"]))


if __name__ == "__main__":
    unittest.main()
