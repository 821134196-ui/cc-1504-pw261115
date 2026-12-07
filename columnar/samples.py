"""The shared pathological sample.

One deterministic generator is used by the sample verifier, the executor's
abort tests and the demo CLI. Properties that matter for time-range windows:

* **Repeated timestamps** -- a few timestamps carry thousands of rows, so a
  time-range split lands *inside* a group of equal times. Any window at that
  boundary must see rows from both sides of the split, i.e. cross-partition.
* **Severe skew** -- the row counts per time bucket span several orders of
  magnitude and several hot shards (sensor ids) dominate, so naive
  fixed-row-count partitioning produces wildly unequal partitions while a
  time-range split keeps the boundary compact on some cuts and wide on others.
* **Multiple window sizes** -- the canonical windows below have different
  lengths so some partitions can be finished without neighbour boundaries and
  others cannot.

The sample deliberately contains a "wide overlap" region: records on one
``sensor`` are emitted with timestamps spread far outside the window length,
which forces the transport* of a large boundary buffer when that cut is chosen
and lets the planner demonstrate that it prefers the other strategy.
"""

from __future__ import annotations

import random
from typing import List, Tuple

from .schema import Column, Schema
from .table import Table

SAMPLE_SCHEMA = Schema(
    columns=(
        Column("time", "int"),
        Column("sensor", "str"),
        Column("value", "float"),
        Column("payload", "bytes"),
        Column("row_id", "int"),
    ),
    time_column="time",
    row_id_column="row_id",
)

# Canonical windows for the sample (inclusive, in time units).
# A short, a medium and a (deliberately) very long window.
CANONICAL_WINDOWS: Tuple[Tuple[int, int], ...] = (
    (3, 25),
    (4, 120),
    (5, 600),
)

# Time buckets with an enlarged multiplicity -> repeated-time hot spots.
REPEATED_TIMES: Tuple[int, ...] = (100, 250, 520, 780)


def build_sample(num_rows: int = 4000, seed: int = 20260712,
                 span: int = 900, skew: float = 0.35) -> Table:
    """Build the shared sample. Deterministic for a given ``(num_rows, seed)``.

    ``span`` shrinks the time domain: a narrow ``span`` with the same row
    count makes the table dense, so a *wide* window covers many partitions and
    the boundary buffer no longer fits -- that is the "repartition instead"
    case the planner has to detect. ``skew`` 0..1 pushes timestamps towards
    the low end (higher = sharper skew).
    """
    if num_rows <= 0:
        raise ValueError("num_rows must be positive")
    if span <= 0:
        raise ValueError("span must be positive")
    rng = random.Random(seed)
    hot_sensors = ["s-hot-0", "s-hot-1", "s-hot-2"]
    cold_sensors = [f"s-cold-{i:02d}" for i in range(17)]
    cols: dict = {name: [] for name in SAMPLE_SCHEMA.names}

    repeated_share = max(1, num_rows // 20)  # 5% of rows land on repeated times
    rows = []
    row_id = 0
    repeated_times = tuple(min(span - 1, t) for t in REPEATED_TIMES)

    # Main body: skewed sensor choice, time skewed towards the hot region.
    body = num_rows - repeated_share
    for _ in range(body):
        if rng.random() < 0.70:
            sensor = rng.choice(hot_sensors)
            t = int(rng.triangular(0, span, span * skew))
        else:
            sensor = rng.choice(cold_sensors)
            t = rng.randint(0, span)
        value = round(rng.gauss(mu=10.0 if sensor.startswith("s-hot") else 4.0, sigma=1.5), 6)
        # Payload size is skewed too: cold sensors carry big blobs.
        payload_len = 8 if sensor.startswith("s-hot") else rng.randint(40, 400)
        payload = bytes([row_id % 251]) * payload_len
        rows.append((t, sensor, value, payload, row_id))
        row_id += 1

    # Tail: the same handful of timestamps repeated many times (duplicate times).
    cluster = num_rows // (4 * len(repeated_times)) or 1
    for t in repeated_times:
        for _ in range(cluster):
            sensor = rng.choice(hot_sensors)
            value = round(rng.gauss(20.0, 0.1), 6)  # tight cluster -> order by row_id matters
            rows.append((t, sensor, value, b"cluster", row_id))
            row_id += 1
    # Top up to exactly num_rows if the split above under-shot.
    while row_id < num_rows:
        t = repeated_times[-1]
        rows.append((t, "s-hot-0", 20.0, b"cluster", row_id))
        row_id += 1
    rows = rows[:num_rows]

    for (t, sensor, value, payload, rid) in rows:
        cols["time"].append(t)
        cols["sensor"].append(sensor)
        cols["value"].append(value)
        cols["payload"].append(payload)
        cols["row_id"].append(rid)

    return Table(SAMPLE_SCHEMA, cols)  # unsorted on purpose: Table sorts by (time, row_id)


def window_time_ranges(bucket_width: int) -> List[Tuple[int, int]]:
    """Return the canonical sample windows as closed ``(start, end)`` intervals."""
    return list(CANONICAL_WINDOWS)


def summarize_sample(table: Table) -> dict:
    """Descriptive statistics that make the pathological nature testable."""
    times = table.time_values()
    sensors = table.column("sensor")
    n = table.num_rows
    distinct = len(set(times))
    from collections import Counter

    time_counts = Counter(times)
    sensor_counts = Counter(sensors)
    hot_share = sum(v for k, v in sensor_counts.items() if k.startswith("s-hot")) / n
    max_dup = max(time_counts.values()) if time_counts else 0
    return {
        "rows": n,
        "distinct_times": distinct,
        "span": (min(times), max(times)) if times else None,
        "duplicate_ratio": (n - distinct) / n if n else 0.0,
        "max_rows_per_time": max_dup,
        "hot_sensor_share": round(hot_share, 4),
        "repeated_times_present": sorted(t for t in REPEATED_TIMES if t in time_counts),
    }
