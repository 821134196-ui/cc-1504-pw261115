"""A small columnar execution engine with time-range windowing.

Layout of the package:

* :mod:`columnar.schema`    -- shared type descriptors / frame schema
* :mod:`columnar.frames`    -- columnar batches (columns are object-type arrays)
* :mod:`columnar.table`     -- in-memory table split into frames
* :mod:`columnar.samples`   -- the shared pathological sample generator
* :mod:`columnar.windows`   -- window specs and the vectorised window kernel
* :mod:`columnar.segments`  -- deterministic frame partitioning over (time, row_id)
* :mod:`columnar.planner`   -- the cost model choosing rebalance vs. boundary carry
* :mod:`columnar.executor`  -- partitioned planning + resume ranges + tallying
"""

__version__ = "0.1.0"
