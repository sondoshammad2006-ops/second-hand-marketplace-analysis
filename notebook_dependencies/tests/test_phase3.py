"""Regression and artifact checks for Phase 3 EDA."""
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from phase3_eda import descriptive, paired_correlation, prepare_tables, load_data, protect, missing_summary, focused_values
from phase3_eda import age_distribution_figure, plotting, age_price_points, RELEVANT_COLUMNS


def fixture():
    return pd.DataFrame({
        "record_id": ["a", "b", "c", "d", "e"],
        "source_student_id": ["1", "1", "2", "2", "3"],
        "source_file": ["fixture"] * 5, "source_row": [str(i) for i in range(5)],
        "category": ["Devices", "Devices", "Cases", "Devices", "Cases"],
        "currency": ["USD", "USD", "ILS", "", "USD"],
        "currency_resolution": ["ISO_currency_code", "project_convention_USD",
                                "ISO_currency_code", "missing", "ISO_currency_code"],
        "age_context_status": ["unverified_source_estimate"] * 5,
        "quality_flags": ["", "", "", "", ""],
        "age": pd.array([1, None, 3, 4, 5], dtype="Float64"),
        "condition": pd.array([1, 2, 3, 4, None], dtype="Int64"),
        "price": pd.array([10, 30, 1000, 999999, None], dtype="Float64"),
    })


class EDATests(unittest.TestCase):
    def test_scatter_preserves_all_coordinates_without_jitter(self):
        from unittest.mock import Mock
        frame = fixture().dropna(subset=["age", "price"])
        ax = Mock()
        age_price_points(ax, frame)
        args = ax.scatter.call_args.args
        pd.testing.assert_series_equal(args[0], frame.age)
        pd.testing.assert_series_equal(args[1], frame.price)
        self.assertEqual(len(args[0]), len(frame))
        self.assertNotIn("link", RELEVANT_COLUMNS)
        self.assertEqual(len(RELEVANT_COLUMNS), 9)
    def test_age_figure_covers_full_sample_and_exact_tail(self):
        frame, _, _ = load_data(Path(__file__).resolve().parents[1])
        before = frame.copy(deep=True)
        plt, _ = plotting(Path(__file__).resolve().parents[1] / "phase3_outputs")
        fig = age_distribution_figure(frame, plt)
        histogram, tail = fig.axes
        # The final patch is the shaded tail region, not a histogram bin.
        self.assertEqual(sum(patch.get_height() for patch in histogram.patches[:40]), frame.age.notna().sum())
        expected = frame.loc[frame.age > frame.age.quantile(.95), "age"].value_counts().sort_index()
        offsets = tail.collections[1].get_offsets()
        np.testing.assert_allclose(offsets[:, 0], expected.index.astype(float))
        np.testing.assert_allclose(offsets[:, 1], expected.values.astype(float))
        self.assertEqual(tail.get_xscale(), "linear")
        self.assertEqual(tail.get_yscale(), "linear")
        pd.testing.assert_frame_equal(frame, before)
        plt.close(fig)

    def test_missing_values_counts_and_denominators(self):
        frame = fixture()
        frame["title"] = ["valid", "", "   ", None, "valid"]
        result = missing_summary(frame).set_index("column")
        self.assertEqual(result.loc["title", "missing_count"], 3)
        self.assertEqual(result.loc["title", "percent_all_records"], 60)
        self.assertEqual(result.loc["currency", "missing_count"], 1)
        self.assertEqual(result.loc["category", "missing_count"], 0)
        self.assertTrue((result.records == 5).all())

    def test_display_window_retains_boundary_ties_and_original_values(self):
        series = pd.Series([0.] * 98 + [10., 1000., None])
        before = series.copy()
        visible, upper, outside = focused_values(series)
        self.assertEqual(upper, 0)
        self.assertEqual(len(visible), 98)
        self.assertEqual(outside, 2)
        self.assertEqual(len(visible) + outside, series.notna().sum())
        pd.testing.assert_series_equal(series, before)

    def test_price_units_are_never_pooled(self):
        tables = prepare_tables(fixture())
        stats = tables["price_descriptive_by_currency"].set_index("currency")
        self.assertEqual(set(stats.index), {"USD", "ILS"})
        self.assertEqual(stats.loc["USD", "mean"], 20)
        self.assertEqual(stats.loc["ILS", "mean"], 1000)
        self.assertEqual(stats["n"].sum(), 3)
        self.assertFalse(tables["record_availability"].iloc[3]["price_summary_eligible"])

    def test_sample_sd_and_single_observation(self):
        result = descriptive(pd.Series([10., 30., None]))
        self.assertAlmostEqual(result["sample_std"], np.sqrt(200))
        self.assertEqual(result["median"], 20)
        self.assertTrue(np.isnan(descriptive(pd.Series([5.]))["sample_std"]))

    def test_spearman_ties_and_pairwise_missingness(self):
        n, rho = paired_correlation(pd.Series([1, 2, 2, 4]), pd.Series([10, 20, 20, 40]))
        self.assertEqual(n, 4)
        self.assertAlmostEqual(rho, 1)
        n, rho = paired_correlation(pd.Series([1, 2, None, 4]), pd.Series([4, 3, 2, 1]))
        self.assertEqual(n, 3)
        self.assertAlmostEqual(rho, -1)

    def test_undefined_correlations(self):
        n, rho = paired_correlation(pd.Series([1, None, 3]), pd.Series([3, 2, 1]))
        self.assertEqual(n, 2)
        self.assertTrue(np.isnan(rho))
        n, rho = paired_correlation(pd.Series([1, 1, 1]), pd.Series([1, 2, 3]))
        self.assertEqual(n, 3)
        self.assertTrue(np.isnan(rho))

    def test_missing_condition_and_multivariate_denominators(self):
        tables = prepare_tables(fixture())
        condition = tables["condition_frequency"].set_index("condition")
        self.assertEqual(condition.loc["Missing", "count"], 1)
        self.assertEqual(condition["count"].sum(), 5)
        self.assertEqual(tables["price_by_category_condition_currency"]["n"].sum(), 3)
        self.assertEqual(tables["price_by_age_band_condition_category_currency"]["n"].sum(), 3)

    def test_primary_USD_keeps_convention_and_sensitivity_is_labeled(self):
        tables = prepare_tables(fixture())
        result = tables["usd_currency_convention_sensitivity"]
        self.assertEqual(result.iloc[0]["records"], 3)
        self.assertEqual(result.iloc[0]["n"], 2)
        self.assertEqual(result.iloc[1]["records"], 2)
        self.assertEqual(result.iloc[1]["n"], 1)

    def test_all_records_and_original_values_remain(self):
        frame = fixture()
        before = frame.copy(deep=True)
        frame.loc[4, "price"] = 0
        frame.loc[3, "age"] = 4000
        before = frame.copy(deep=True)
        tables = prepare_tables(frame)
        pd.testing.assert_frame_equal(frame, before)
        self.assertEqual(set(tables["record_availability"].record_id), set(frame.record_id))
        self.assertEqual(tables["reported_age_descriptive"].iloc[0]["maximum"], 4000)
        self.assertEqual(tables["price_descriptive_by_currency"]["minimum"].min(), 0)
        self.assertEqual(np.log1p(0), 0)

    def test_published_artifacts_and_protected_inputs(self):
        root = Path(__file__).resolve().parents[1]
        output = root / "phase3_outputs"
        protect(root, output)
        frame, audit, digest = load_data(root)
        summary = json.loads((output / "analysis_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["records"], len(frame))
        self.assertEqual(summary["cleaned_sha256"], digest)
        self.assertEqual(summary["held_duplicate_records"], 12)
        self.assertTrue(all(value == "PASS" for value in summary["tests"].values()))
        saved = pd.read_csv(output / "tables/record_availability.csv", dtype="string",
                            keep_default_na=False)
        self.assertEqual(set(saved.record_id), set(frame.record_id))
        hashes = json.loads((output / "artifact_hashes.json").read_text(encoding="utf-8"))
        self.assertEqual(len(summary["figures"]), 20)
        missing = pd.read_csv(output / "tables/missing_values_summary.csv").set_index("column")
        self.assertEqual(missing.loc["age", "missing_count"], frame.age.isna().sum())
        self.assertEqual(missing.loc["currency", "missing_count"], (frame.currency == "").sum())
        for name, expected in hashes.items():
            self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), expected)
        report = (output / "PHASE_3.md").read_text(encoding="utf-8")
        self.assertIn("Section 5 Insight Discovery is outside this phase", report)


if __name__ == "__main__":
    unittest.main()

