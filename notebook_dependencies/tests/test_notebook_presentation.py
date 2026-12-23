"""Presentation regressions: complete HTML, standard MIME, output order and failures."""
import base64
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import pandas as pd
from PIL import Image

from notebook_presentation import capture_display, show_table, show_figure


class NotebookPresentationTests(unittest.TestCase):
    def test_html_tables_preserve_all_rows_long_values_and_identifier_text(self):
        frame = pd.DataFrame({"Item ID": [f"{i:03d}" for i in range(120)],
                              "Evidence": ["<script>literal & source</script>" + "x" * 300] * 120})
        before = frame.copy(deep=True)
        outputs = []
        with capture_display(lambda data, metadata: outputs.append((data, metadata))):
            show_table(frame, "Reconciliation", details=True)
        html = outputs[0][0]["text/html"]
        self.assertEqual(html.count("<td "), 240)
        self.assertIn("119", html)
        self.assertIn("000", html)
        self.assertIn("x" * 300, html)
        self.assertIn("&lt;script&gt;literal &amp; source&lt;/script&gt;", html)
        self.assertNotIn("<script>", html)
        self.assertEqual(outputs[0][1]["marketplace"]["rows"], 120)
        pd.testing.assert_frame_equal(frame, before)

    def test_native_jupyter_and_runner_publish_identical_embedded_figure_bytes(self):
        root = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(prefix=".presentation-test-", dir=root) as temporary:
            folder = Path(temporary).resolve()
            self.assertTrue(folder.is_relative_to(root))
            image = folder / "example.png"
            Image.new("RGB", (3, 2), "white").save(image)
            captured = []
            with capture_display(lambda data, metadata: captured.append((data, metadata))):
                show_figure(image, 1, "Original figure")
            native = []
            module = types.ModuleType("IPython.display")
            module.display = lambda data, raw, metadata: native.append((data, metadata)) if raw else self.fail("Expected raw MIME")
            with capture_display(None), patch.dict(sys.modules, {"IPython": types.ModuleType("IPython"), "IPython.display": module}):
                show_figure(image, 1, "Original figure")
            self.assertEqual(native, captured)
            payload = base64.b64decode(captured[1][0]["image/png"], validate=True)
            self.assertEqual(payload, image.read_bytes())
            self.assertEqual(captured[1][1]["marketplace"]["sha256"], hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    unittest.main()
