#!/usr/bin/env python3
"""Run the whole story on the shared pathological sample.

Examples
--------
    python3 scripts/run_sample.py                # plan, execute, verify, abort+resume
    python3 scripts/run_sample.py --windows short  # only the short window
    python3 scripts/run_sample.py --force repartition --workers 8
    python3 scripts/run_sample.py --json         # machine-readable report
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from columnar.executor import (ExecutionAborted, execute_plan, forced_plan,
                               recompute_partition_ids, resume)
from columnar.planner import early_completion_report, make_plan
from columnar.reference import compare_frames, per_row_report, run_reference
from columnar.samples import build_sample, summarize_sample
from columnar.windows import WindowSpec

WINDOW_SETS = {
    "all": [WindowSpec("w3", -3, 25, "count"),
            WindowSpec("w120", -4, 120, "sum"),
            WindowSpec("w600", -5, 600, "max")],
    "short": [WindowSpec("w3", -3, 25, "count")],
    "mixed": [WindowSpec("short", -3, 25, "count"),
              WindowSpec("medium", -4, 120, "mean")],
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=4000)
    ap.add_argument("--span", type=int, default=900,
                    help="time domain width; shrink it to make data dense")
    ap.add_argument("--skew", type=float, default=0.35,
                    help="time skew 0..1 (higher = more rows near t=0)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--base-target-rows", type=int, default=250)
    ap.add_argument("--windows", choices=sorted(WINDOW_SETS), default="all")
    ap.add_argument("--force", choices=("boundary_carry", "repartition"))
    ap.add_argument("--overlap-rows", type=int, default=0,
                    help="make incoming partitions share this many boundary rows")
    ap.add_argument("--kill-at", type=int, default=None,
                    help="abort after N committed partitions, then resume")
    ap.add_argument("--no-abort", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    specs = WINDOW_SETS[args.windows]
    table = build_sample(args.rows, span=args.span, skew=args.skew)
    reference = run_reference(table, specs)

    if args.force:
        decision = forced_plan(table, specs, args.force, workers=args.workers,
                               base_target_rows=args.base_target_rows,
                               overlap_rows=args.overlap_rows)
    else:
        decision = make_plan(table, specs, workers=args.workers,
                             base_target_rows=args.base_target_rows,
                             overlap_rows=args.overlap_rows)

    report = {"sample": summarize_sample(table),
              "plan": decision.explain(),
              "windows": {w.name: [w.start, w.end, w.agg, w.mode] for w in specs},
              "early": early_completion_report(decision)}

    run = execute_plan(table, specs, decision, workers=args.workers)
    cmp = compare_frames(run.frame(), reference, specs)
    report["run"] = run.ledger()
    report["verify"] = cmp
    report["reference"] = per_row_report(reference, specs)

    abort_report = None
    kill_at = args.kill_at
    if kill_at is None and not args.no_abort:
        kill_at = max(1, len(decision.chosen.tasks) // 2)
    if kill_at:
        try:
            execute_plan(table, specs, decision, workers=args.workers,
                         kill_at=kill_at, commit_order=list(range(len(decision.chosen.tasks)))[::-1])
        except ExecutionAborted as aborted:
            pending = recompute_partition_ids(aborted)
            final, recomputed = resume(table, specs, decision, aborted,
                                       workers=args.workers)
            aborted_cmp = compare_frames(final.frame(), reference, specs)
            abort_report = {
                "kill_at": kill_at,
                "committed_before_abort": list(aborted.run.committed_partitions),
                "killed_at_abort": list(aborted.run.killed_partitions),
                "recomputed": recomputed,
                "recomputed_equals_pending": sorted(recomputed) == sorted(pending),
                "total_partitions": len(decision.chosen.tasks),
                "verify_after_resume": aborted_cmp,
                "wire_bytes_attempt1": aborted.run.wire_sent_bytes,
                "wire_bytes_resume": final.wire_sent_bytes - aborted.run.wire_sent_bytes,
            }
        except Exception as exc:  # noqa: BLE001
            abort_report = {"error": repr(exc)}
    report["abort_resume"] = abort_report

    # A/B: measure the opposite strategy's actual cross-process read volume.
    other = "repartition" if decision.chosen.strategy == "boundary_carry" else "boundary_carry"
    try:
        alt_decision = forced_plan(table, specs, other, workers=args.workers,
                                   base_target_rows=args.base_target_rows,
                                   overlap_rows=args.overlap_rows)
        alt_run = execute_plan(table, specs, alt_decision, workers=args.workers)
        alt_cmp = compare_frames(alt_run.frame(), reference, specs)
        report["alternate"] = {"strategy": other, "ledger": alt_run.ledger(),
                               "verify": alt_cmp}
    except Exception as exc:  # noqa: BLE001
        report["alternate"] = {"strategy": other, "error": repr(exc)}

    if args.json:
        print(json.dumps(report, indent=2, default=str))
        return 0 if cmp["match"] else 1

    # Human report -----------------------------------------------------------
    s = report["sample"]
    print(f"sample: {s['rows']} rows, {s['distinct_times']} distinct times, "
          f"{s['duplicate_ratio']:.1%} duplicates, max {s['max_rows_per_time']} rows/time, "
          f"hot sensor share {s['hot_sensor_share']:.1%}")
    print(f"repeated-time hot spots present: {s['repeated_times_present']}")
    print("\nplan:\n" + report["plan"])
    print("\nearly completion (windows answerable without neighbours):")
    for name, info in report["early"]["windows"].items():
        print(f"  {name:<8} local {info['local_rows']}/{info['owned_rows']} rows "
              f"({info['early_fraction']:.1%}); partitions fully local "
              f"{info['early_partitions']}/{info['partitions']}")
    print("\nrun:")
    for rec in report["run"]["partitions"]:
        print(f"  p{rec['partition']:<3} rows={rec['owned_rows']:<5} halo={rec['halo_rows']:<5} "
              f"halo_bytes={rec['halo_bytes']:<7} "
              f"early={rec['early_windows']}")
    print(f"  total halo bytes: {report['run']['halo_bytes']}  "
          f"wire sent: {report['run']['wire_bytes']['sent_to_workers']}")
    print(f"\nverify vs single-machine: match={cmp['match']} "
          f"rows={cmp['rows']} values_checked={cmp['values_checked']}")
    if not cmp["match"]:
        print("  problems:", cmp["problems"][:5])
    if abort_report and "error" not in abort_report:
        print(f"\nabort after {abort_report['kill_at']} committed: "
              f"committed={abort_report['committed_before_abort']} "
              f"killed={abort_report['killed_at_abort']}")
        print(f"  recomputed {abort_report['recomputed']} "
              f"(== all uncommitted: {abort_report['recomputed_equals_pending']}); "
              f"resume wire bytes {abort_report['wire_bytes_resume']}")
        print(f"  verify after resume: match={abort_report['verify_after_resume']['match']}")
    elif abort_report:
        print("\nabort/resume error:", abort_report["error"])
    alt = report["alternate"]
    if "ledger" in alt:
        print(f"\nalternate strategy {alt['strategy']}: "
              f"partitions={len(alt['ledger']['partitions'])} "
              f"halo_bytes={alt['ledger']['halo_bytes']} "
              f"wire_sent={alt['ledger']['wire_bytes']['sent_to_workers']} "
              f"match={alt['verify']['match']}")
    else:
        print(f"\nalternate strategy {alt['strategy']}: {alt.get('error')}")
    return 0 if cmp["match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
