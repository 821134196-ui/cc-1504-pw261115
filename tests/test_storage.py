import unittest

from columnar.frames import Frame
from columnar.schema import Column, Schema
from columnar.table import Table


def make_schema():
    return Schema((Column("time", "int"), Column("row_id", "int"),
                  Column("value", "float")), "time", "row_id")


class TableTests(unittest.TestCase):
    def test_sorts_by_time_then_row_id(self):
        schema = make_schema()
        table = Table(schema, {"time": [5, 1, 5, 1], "row_id": [9, 40, 2, 7],
                               "value": [1.0, 2.0, 3.0, 4.0]})
        self.assertEqual(table.time_values(), [1, 1, 5, 5])
        self.assertEqual(table.row_id_values(), [7, 40, 2, 9])

    def test_duplicate_times_keep_deterministic_order(self):
        schema = make_schema()
        table = Table(schema, {"time": [3, 3, 3], "row_id": [5, 2, 4],
                               "value": [10.0, 20.0, 30.0]})
        self.assertEqual(table.key_at(0), (3, 2))
        self.assertEqual(table.key_at(1), (3, 4))
        self.assertEqual(table.column("value"), [20.0, 30.0, 10.0])

    def test_frame_slicing_preserves_order(self):
        schema = make_schema()
        table = Table(schema, {"time": [1, 1, 2, 2, 3], "row_id": [1, 2, 3, 4, 5],
                               "value": [1.0, 2.0, 3.0, 4.0, 5.0]})
        frames = list(table.frames(2))
        self.assertEqual([f.num_rows for f in frames], [2, 2, 1])
        rebuilt = frames[0].concat(frames[1:])
        self.assertEqual(rebuilt.time_values(), table.time_values())
        self.assertEqual(rebuilt.columns["value"], table.column("value"))


class FrameTests(unittest.TestCase):
    def test_rejects_ragged_columns(self):
        schema = make_schema()
        with self.assertRaises(ValueError):
            Frame(schema, {"time": [1], "row_id": [1], "value": []})

    def test_encode_round_trip(self):
        schema = make_schema()
        frame = Frame(schema, {"time": [1, 2], "row_id": [1, 2],
                               "value": [1.5, 2.5]})
        decoded = Frame.decode(frame.encode())
        self.assertEqual(decoded.time_values(), [1, 2])
        self.assertEqual(decoded.columns["value"], [1.5, 2.5])

    def test_digest_is_content_sensitive(self):
        schema = make_schema()
        a = Frame(schema, {"time": [1], "row_id": [1], "value": [1.0]})
        b = Frame(schema, {"time": [1], "row_id": [1], "value": [2.0]})
        self.assertNotEqual(a.digest(), b.digest())


if __name__ == "__main__":
    unittest.main()
