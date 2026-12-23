import unittest
import pandas as pd
from phase1_io import project_path
from clean_marketplace import parse_age, parse_condition, parse_price, currency, category, restore_malformed, outliers


class CleaningTests(unittest.TestCase):
    def test_explicit_months_and_source_typo(self):
        self.assertAlmostEqual(parse_age("2 months")[0], 1 / 6)
        self.assertEqual(parse_age("3 moths")[0], .25)
        self.assertEqual(parse_age(" 2  years ")[0], 2)
        self.assertEqual(parse_age("150")[0], 150)
        self.assertEqual(parse_age("4000")[0], 4000)

    def test_ambiguous_and_invalid_ages(self):
        for value in ("1-2 years", "-1", "unknown"):
            self.assertIsNone(parse_age(value)[0])

    def test_condition_scale(self):
        self.assertEqual(parse_condition("4 — Good")[0], 4)
        self.assertEqual(parse_condition("Like new")[0], 5)
        for value in ("9", "4 — Poor", "3.5"):
            self.assertIsNone(parse_condition(value)[0])

    def test_price_grouping(self):
        self.assertEqual(parse_price("1,589.00")[0], 1589)
        self.assertEqual(parse_price("180,000.")[0], 180000)
        self.assertEqual(parse_price("0")[0], 0)
        for value in ("-10", "1,20", "USD 20"):
            self.assertIsNone(parse_price(value)[0])

    def test_approved_currency_convention(self):
        self.assertEqual(currency("NIS")[0], "ILS")
        self.assertEqual(currency("₪")[0], "ILS")
        self.assertEqual(currency(" usd ")[0], "USD")
        self.assertEqual(currency("dollar"), ("USD", "project_convention_USD"))

    def test_category_crosswalk(self):
        self.assertEqual(category("Kitchen & Household"), "Kitchen and household")
        self.assertEqual(category("sports equipments"), "Sports equipment")
        self.assertEqual(category("Camera"), "Camera")
        self.assertEqual(category("Furniture & Home Decor"), "Furniture and home decor")

    def test_unquoted_description_recovery(self):
        import json
        names = ["item_id", "item_photo", "title", "description", "category",
                 "age", "condition", "price", "currency"]
        row = {"item_id": "001", "title": "Book", "unmapped_csv_fields": json.dumps(
            ["001", "001.jpg", "Book", "One", " two", "Books", "1", "4", "10", "USD"]
        )}
        table = {"column_mapping": [{"integrated": n} for n in names]}
        result, _ = restore_malformed(row, table)
        self.assertEqual(result["description"], "One, two")
        self.assertEqual(result["category"], "Books")
        self.assertEqual(result["price"], "10")
        row["unmapped_csv_fields"] = json.dumps(
            ["001", "001.jpg", "Book", "One", " two", "Books", "1", "9", "10", "USD"]
        )
        with self.assertRaises(ValueError):
            restore_malformed(row, table)

    def test_quotes_after_spaces(self):
        import json
        names = ["item_id", "title", "description", "category", "age", "condition", "price", "currency"]
        row = {"item_id": "1", "title": "Book", "unmapped_csv_fields": json.dumps(
            ["1", " Book", ' "One', ' two"', " Books", " 2", " 3", " 5", " USD"]
        )}
        table = {"column_mapping": [{"integrated": n} for n in names]}
        result, _ = restore_malformed(row, table)
        self.assertEqual(result["description"], "One, two")

    def test_currency_specific_outliers_retained(self):
        frame = pd.DataFrame({
            "price": [1., 2., 3., 4., 5., 6., 7., 100., 90000.],
            "category": ["Tools"] * 9, "currency": ["USD"] * 8 + ["IQD"],
            "title": ["Tool"] * 9, "description": ["Source listing"] * 9,
        })
        original = frame.copy()
        flags, thresholds = outliers(frame, "price", ["category", "currency"])
        self.assertEqual([f["index"] for f in flags], [7])
        self.assertEqual(len(thresholds), 1)
        pd.testing.assert_frame_equal(frame, original)

    def test_constant_groups(self):
        frame = pd.DataFrame({
            "age": [1.] * 10, "category": ["Tools"] * 10,
            "title": ["Tool"] * 10, "description": [""] * 10,
        })
        self.assertEqual(outliers(frame, "age", ["category"]), ([], []))




class ApprovedRevisionTests(unittest.TestCase):
    def test_lookup_candidate_hash_and_unknown_evidence(self):
        from phase2_evidence import resolve_image_hash
        lookup = {"candidate_files": ["images/car.jpg"]}
        self.assertEqual(resolve_image_hash(
            lookup, {"images/car.jpg": {"sha256": "verified-hash"}}
        ), "verified-hash")
        self.assertIsNone(resolve_image_hash(lookup, {}))
        self.assertIsNone(resolve_image_hash(
            {"candidate_files": ["a.jpg", "b.jpg"], "sha256": "unreliable"}, {}
        ))

    def test_nonfinite_numeric_rejection(self):
        import math
        self.assertIsNone(parse_age("9" * 400)[0])
        self.assertIsNone(parse_price("9" * 400)[0])
        for parser in (parse_age, parse_price, parse_condition):
            for token in ("NaN", "inf", "-Infinity"):
                self.assertIsNone(parser(token)[0])
        self.assertTrue(math.isfinite(parse_age("216")[0]))

    def test_missing_tokens_do_not_impute(self):
        for parser in (parse_age, parse_price, parse_condition):
            for token in ("", " ", "Unknown", "Unkown", "n/a"):
                self.assertEqual(parser(token), (None, "missing"))
        self.assertEqual(currency("Unknown"), ("", "missing"))
        self.assertEqual(category("Unknown"), "")
        self.assertEqual(parse_price("0")[0], 0)

    def test_conservative_categories_keep_distinct_meanings(self):
        self.assertEqual(category("Phone Accessories"), "Phone Accessories")
        self.assertEqual(category("Mobile & Tablet Accessories"), "Mobile and tablet accessories")
        self.assertEqual(category("Electric Bicycles"), "Electric Bicycles")
        self.assertEqual(category("Bicycle"), "Bicycle")
        self.assertEqual(category("Video Game"), "Video game")
        self.assertEqual(category("Video Game Console"), "Video game console")
        self.assertEqual(category("Household Appliances"), "Household appliances")
        self.assertEqual(category("Laptops"), "Laptops")
        self.assertEqual(category("Phones"), "Phones")
        self.assertEqual(category("Clothing"), "Clothing")
        self.assertEqual(category("Other"), "Other")
        self.assertEqual(category("Health & Personal Care"), "Health and personal care")
        self.assertEqual(category("Electronics and Accessories"), "Electronics and accessories")
        self.assertEqual(category("Science Textbooks"), "Science textbooks")

    def test_only_genuine_category_name_equivalents_merge(self):
        pairs = [
            (" Electronics ", "Electronics"), ("electronics", "Electronics"),
            ("Clothing & Accessories", "Clothing and accessories"),
            ("sports equipments", "Sports equipment"),
            ("Book", "Books"), ("Musical Instrument", "Musical instruments"),
            ("Home décor", "Home decor"), ("Games and toys", "Toys and games"),
        ]
        for original, expected in pairs:
            self.assertEqual(category(original), expected)
        self.assertEqual(len({category(v) for v in ("Bicycle", "Electric Bicycles", "Sports equipment")}), 3)
        self.assertEqual(len({category(v) for v in ("Kitchen", "Kitchen & Household", "Household Appliances")}), 3)

    def test_phone_case_inference_cannot_replace_existing_choice(self):
        from phase2_evidence import category_inferences
        fixture = pd.DataFrame([{
            "source_student_id": "1220352", "source_row": "12",
            "title": "Used iPhone 15 Pro Max Phone Case",
            "description": "A transparent protective case designed for the phone",
            "category": "",
        }])
        self.assertEqual(category_inferences(fixture)[0]["target"], "Phone Accessories")
        fixture.loc[0, "category"] = "Electronics"
        with self.assertRaises(ValueError):
            category_inferences(fixture)

    def test_model_age_contradiction_and_rounding(self):
        from phase2_evidence import age_context
        conflict = age_context("Used PlayStation 5 Slim Digital Edition", "", 4, "2026-10-30")
        self.assertEqual(conflict["status"], "strong_model_date_contradiction")
        self.assertIn("blog.playstation.com", conflict["evidence_source"])
        self.assertEqual(conflict["action"], "retain_age_and_flag")
        rounded = age_context("Used Samsung Galaxy A54", "", 4, "2026-10-30")
        self.assertEqual(rounded["status"], "rounding_compatible_unverified")
        ancient = age_context("Antique bowl", "Historical object", 4000, "2026-10-30")
        self.assertEqual(ancient["status"], "historically_plausible_unverified")
        unsupported = age_context("Smartphone", "", 4000, "2026-10-30")
        self.assertEqual(unsupported["status"], "strongly_implausible_modern_mobile_age")
        model_number = age_context("King 2055T Silver Flair Bb Trumpet", "", 3, "2026-10-30")
        self.assertEqual(model_number["status"], "unverified_source_estimate")

    def test_screening_exclusions_are_not_normality_claims(self):
        from phase2_evidence import screening_coverage
        frame = pd.DataFrame({
            "price": pd.array([1.] * 9 + [100., 3., None, 2.], dtype="Float64"),
            "category": ["Tools"] * 10 + ["Rare", "Tools", ""],
            "currency": ["USD"] * 13,
            "record_id": [str(i) for i in range(13)],
            "source_file": ["fixture"] * 13, "source_row": [str(i) for i in range(13)],
            "source_student_id": ["fixture"] * 13,
        })
        coverage = screening_coverage(frame, "price", ["category", "currency"], [])
        counts = pd.Series([entry["status"] for entry in coverage]).value_counts().to_dict()
        self.assertEqual(counts, {"zero_IQR": 10, "small_group": 1,
                                  "missing_numeric_value": 1, "missing_group_value": 1})

    def test_all_actual_source_rows_and_quote_fixtures(self):
        import json
        import os
        from pathlib import Path
        from phase2_evidence import interpret_sources
        root = Path(__file__).resolve().parents[1]
        archive = Path(os.environ.get("PHASE1_ARCHIVE", str(
            root / "sources/compressed-attachments-from-6084002 (1).zip"
        )))
        raw = pd.read_csv(project_path(root, "marketplace_raw.csv"), dtype="string", keep_default_na=False)
        summary = json.loads((root / "integration_validation.json").read_text(encoding="utf-8"))
        tables = {table["source_file"]: table for table in summary["input_inventory"]}
        corrected, recovered, evidence = interpret_sources(archive, raw, tables, restore_malformed)
        self.assertEqual(sum(e["count"] for e in evidence), 30)
        self.assertEqual(len(recovered), 24)
        expectations = {
            "2": "A vintage Sony stereo radio-cassette boombox.",
            "13": "Ten inch musical triangle constructed of 7/16 in stainless steel. Includes leather strap but no striker.",
            "16": "This listing is for The Oxford English Dictionary 2nd Edition 20 Volume Set by J. A. Simpson and E. S. Weiner Published by Oxford University Press.",
        }
        # Match exact source spelling for the dictionary author's initials.
        expectations["16"] = expectations["16"].replace("E. S. Weiner", "E. S. C. Weiner")
        for line, expected in expectations.items():
            index = raw.index[(raw.source_student_id == "1210784") & (raw.source_row == line)][0]
            self.assertEqual(corrected[index][0]["description"], expected)
            self.assertNotEqual(raw.at[index, "description"], expected)
        row = next(r for r in recovered if r["student_id"] == "1231100" and r["source_row"] == "2")
        self.assertEqual(row["recovered"]["category"], "Toys and games")
        self.assertEqual(row["recovered"]["condition"], "5")
        self.assertEqual(row["recovered"]["price"], "16.99")
        self.assertEqual(row["recovered"]["description"],
                         "Iron Man Mark XLVI 6-inch action figure from Civil War series, highly detailed collectible.")

    def test_complete_pipeline_and_all_outputs_reproduce(self):
        import contextlib
        import hashlib
        import io
        import json
        import os
        import shutil
        import tempfile
        from pathlib import Path
        from clean_marketplace import clean, CORE, PROVENANCE
        root = Path(__file__).resolve().parents[1]
        archive = Path(os.environ.get("PHASE1_ARCHIVE", str(
            root / "sources/compressed-attachments-from-6084002 (1).zip"
        )))
        source_inputs = ["marketplace_raw.csv", "integration_validation.json", "phase1_verification.json"]
        fingerprints = {name: hashlib.sha256(project_path(root, name).read_bytes()).hexdigest() for name in source_inputs}
        with tempfile.TemporaryDirectory(prefix=".phase2-test-", dir=root) as temporary:
            output = Path(temporary)
            self.assertTrue(output.resolve().is_relative_to(root))
            for name in source_inputs:
                shutil.copyfile(project_path(root, name), output / name)
            shutil.copytree(root / "config", output / "config")
            with contextlib.redirect_stdout(io.StringIO()):
                frame, audit = clean(output, archive)
            artifacts = ["marketplace_cleaned.csv", "phase2_quality.json", "phase2_changes.csv",
                         "phase2_review.csv", "PHASE_2.md"]
            first = {name: (output / name).read_bytes() for name in artifacts}
            with contextlib.redirect_stdout(io.StringIO()):
                repeat, repeated = clean(output, archive)
            self.assertTrue(all((output / name).read_bytes() == data for name, data in first.items()))
            self.assertTrue(all(status == "PASS" for status in audit["tests"].values()))
            self.assertEqual(audit["operation_counts"]["imputation"], 0)
            self.assertEqual(audit["operation_counts"]["inference"], 1)
            self.assertEqual(len(audit["currency_project_assumptions"]), 10)
            self.assertEqual(len(audit["category_reversal_audit"]), len(frame))
            self.assertEqual(
                audit["category_semantic_reclassifications_reverted"],
                sum(e["semantic_reclassification_reverted"] for e in audit["category_reversal_audit"]),
            )
            for event in audit["category_reversal_audit"]:
                if event["interpreted_source_category"] != "":
                    self.assertEqual(event["category"], category(event["interpreted_source_category"]))
            self.assertEqual(pd.Series([e["student_id"] for e in audit["currency_project_assumptions"]])
                             .value_counts().to_dict(), {"1210482": 9, "1230746": 1})
            inferred = frame[(frame.source_student_id == "1220352") & (frame.source_row == "12")].iloc[0]
            self.assertEqual(inferred.category, "Electronic Device Accessories")
            self.assertEqual(inferred.previous_cleaned_category, "Phone Accessories")
            self.assertEqual(inferred.original_category, "")
            self.assertEqual(inferred.category_resolution, "high_confidence_inference")
            self.assertEqual(len(frame), audit["rows_before"])
            self.assertNotIn("link", frame.columns)
            self.assertNotIn("extra_unnamed_11", frame.columns)
            self.assertIn("unmapped_csv_fields", frame.columns)
            self.assertEqual({e["column"]: e["populated_records"] for e in audit["analytical_schema_exclusions"]},
                             {"link": 15, "extra_unnamed_11": 1})
            self.assertTrue(audit["tests"]["retained_noncore_fields_preserved"] == "PASS")
            self.assertFalse(frame.duplicated(PROVENANCE).any())
            self.assertEqual(len(audit["suspected_duplicate_groups_on_hold"]), 6)
            for group in audit["suspected_duplicate_groups_on_hold"]:
                self.assertEqual(len(group["records"]), 2)
                for record in group["records"]:
                    self.assertIn("HOLD", group["decision"])
                    self.assertIn(record["record_id"], set(frame.record_id))
            groups = {g["group"]: g for g in audit["suspected_duplicate_groups_on_hold"]}
            self.assertEqual(groups["sharp_washing_machine"]["conflicting_fields"]["condition"], [4, 3])
            self.assertEqual(groups["bmw"]["conflicting_fields"]["condition"], [4, 5])
            self.assertEqual(groups["fossil_watch"]["conflicting_fields"]["condition"], [5, None])
            self.assertTrue(groups["sofa"]["verified_technical_evidence"]["identical_image_bytes"])
            self.assertTrue(groups["bmw"]["verified_technical_evidence"]["identical_image_bytes"])
            self.assertEqual(
                groups["bmw"]["records"][0]["image_sha256"],
                groups["bmw"]["records"][1]["image_sha256"],
            )
            self.assertFalse(groups["sharp_washing_machine"]["verified_technical_evidence"]["identical_image_bytes"])
            coverage = audit["IQR_screening_coverage"]
            self.assertEqual(len(coverage), 2 * len(frame))
            farm = next(e for e in audit["targeted_source_reviews"] if e["student_id"] == "1230746")
            self.assertEqual(farm["value"], 800000)
            self.assertEqual(farm["action"], "retain")
            self.assertFalse(farm["external_listing_verified"])
            for entry in audit["targeted_source_reviews"] + audit["outlier_investigations"]:
                self.assertEqual(entry["unit"], "years" if entry["field"] == "age" else entry["currency"])
            report = (output / "PHASE_2.md").read_text(encoding="utf-8")
            self.assertIn("age 216 years", report)
            self.assertNotIn("age 216 USD", report)
            ledger = pd.read_csv(output / "phase2_changes.csv", dtype="string", keep_default_na=False)
            inference = ledger[ledger.operation_type == "inference"]
            self.assertEqual(len(inference), 1)
            self.assertIn("High-confidence", inference.iloc[0]["evidence"])
        self.assertTrue(all(hashlib.sha256(project_path(root, name).read_bytes()).hexdigest() == digest
                            for name, digest in fingerprints.items()))



if __name__ == "__main__":
    unittest.main()
