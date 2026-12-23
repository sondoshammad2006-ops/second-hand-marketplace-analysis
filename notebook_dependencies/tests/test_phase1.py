"""Regression checks for source parsing, preservation and representation selection."""
import unittest
from integrate_marketplace import build_table, header_name, source_tables
from submission_selection import compare_representations
from verify_phase1 import image_candidates
from submission_archive import members
from phase1_io import write_bytes_if_changed

PATH = "compressed-attachments/1234567/100-dataset.csv"
HEADER = ["Item ID", "Title", "Description", "Category", "Age", "Condition", "Price", "Currency"]


class IntegrationTests(unittest.TestCase):
    def test_unchanged_outputs_reused_and_changed_write_failures_propagate(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        root = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(prefix=".write-contract-", dir=root) as temporary:
            folder = Path(temporary).resolve()
            self.assertTrue(folder.is_relative_to(root))
            path = folder / "result.txt"
            path.write_bytes(b"original")
            with patch("phase1_io.tempfile.NamedTemporaryFile", side_effect=PermissionError("locked")) as staged:
                write_bytes_if_changed(path, b"original")
                staged.assert_not_called()
                with self.assertRaises(PermissionError):
                    write_bytes_if_changed(path, b"changed")
            self.assertEqual(path.read_bytes(), b"original")

    def test_duplicate_zip_members_are_rejected(self):
        import io
        import warnings
        from zipfile import ZipFile
        source = io.BytesIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with ZipFile(source, "w") as archive:
                archive.writestr("dataset.csv", "first")
                archive.writestr("dataset.csv", "second")
        source.seek(0)
        with self.assertRaisesRegex(ValueError, "Duplicate ZIP"):
            list(members(source))

    def test_multiline_csv_and_literal_values(self):
        data = ('Item ID,Title,Description,Category,Age,Condition,Price,Currency\r\n'
                '001,NA,"first\nsecond",Books,,4,"1,200", ILS\r\n').encode()
        _, rows, storage = next(source_tables(PATH, data))
        records, _ = build_table(PATH, "", rows, storage, 0)
        self.assertEqual(records[0]["item_id"], "001")
        self.assertEqual(records[0]["title"], "NA")
        self.assertEqual(records[0]["description"], "first\nsecond")
        self.assertEqual(records[0]["price"], "1,200")
        self.assertEqual(records[0]["currency"], " ILS")

    def test_ragged_fields_are_not_shifted(self):
        tokens = ["001", "Book", "part one", "part two", "Books", "2", "4", "10", "USD"]
        rows, inventory = build_table(PATH, "", [(1, HEADER), (2, tokens)], "test", 0)
        import json
        self.assertEqual(json.loads(rows[0]["unmapped_csv_fields"]), tokens)
        self.assertEqual(rows[0]["title"], "Book")
        self.assertEqual(rows[0]["description"], "")
        self.assertEqual(rows[0]["currency"], "")
        self.assertEqual(inventory["ragged_csv_rows"], [2])

    def test_colliding_headers_and_extra_cells_preserved(self):
        header = HEADER + ["ID", "source_file", None]
        rows, _ = build_table(PATH, "", [(1, header), (2, ["1"] * len(header))], "test", 0)
        self.assertEqual(rows[0]["extra_item_id_9"], "1")
        self.assertEqual(rows[0]["extra_source_file_10"], "1")
        self.assertEqual(rows[0]["extra_unnamed_11"], "1")
        self.assertEqual(rows[0]["source_file"], PATH)

    def test_equivalent_formats_align_by_item(self):
        a = {"source_file": "a", "source_sheet": ""}
        b = {"source_file": "b", "source_sheet": ""}
        rows = {
            ("a", ""): [{"item_id": "1", "title": "book", "price": "10", "source_row": "2"}],
            ("b", ""): [{"item_id": "1", "title": "book", "price": "10.0", "source_row": "3"}],
        }
        diffs = compare_representations(a, b, rows, ("source_row",))
        self.assertEqual(diffs[0]["field"], "price")
        rows[("b", "")][0]["item_id"] = "2"
        with self.assertRaises(ValueError):
            compare_representations(a, b, rows, ("source_row",))

    def test_image_candidate_does_not_claim_visual_match(self):
        entry = {"reference": "item_001.jpg", "item_id": "item_001"}
        reason, paths = image_candidates(entry, ["images/item_001.png"])
        self.assertEqual(reason, "extension_mismatch")
        self.assertEqual(paths, ["images/item_001.png"])
        self.assertEqual(entry["reference"], "item_001.jpg")


if __name__ == "__main__":
    unittest.main()
