"""Phase 2 data quality assessment and conservative, auditable cleaning."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from phase1_io import project_path, write_text_if_changed
from category_consolidation import apply_approved_categories
from phase2_evidence import (
    MODEL_REFERENCES, archive_digest, interpret_sources, category_inferences,
    age_context, screening_coverage, targeted_reviews, suspected_duplicates,
)

CORE = ["item_id", "item_photo", "title", "description", "category", "age",
        "condition", "price", "currency"]
PROVENANCE = ["source_file", "source_sheet", "source_row", "source_student_id"]
EXCLUDED_ANALYTICAL_COLUMNS = {
    "link": "Student 1230656 workbook listing-caption column; not a required attribute or used for image lookup",
    "extra_unnamed_11": "Student 1230318 unnamed author-signature cell; not an item characteristic",
}
MISSING = {"", "unknown", "unkown", "unknow", "n/a", "null", "none"}
CURRENCIES = {"ILS", "USD", "GBP", "EUR", "CHF", "JOD", "AED", "SGD", "EGP",
              "SAR", "TWD", "AUD", "LYD", "IQD", "INR", "SEK"}
CURRENCY_ALIASES = {"nis": "ILS", "shekel": "ILS", "₪": "ILS"}
CONDITIONS = {"very poor": 1, "poor": 2, "fair": 3, "good": 4, "like new": 5}
# Only equivalent name forms are permitted. Related product categories stay distinct.
CATEGORY_GROUPS = {
    "Books": ["book"],
    "Musical instruments": ["musical instrument"],
    "Sports equipment": ["sports equipments"],
    "Kitchen and household items": ["kitchen and household item"],
    "Home decor": ["home décor"],
    "Cars": ["car"],
    "Toys and games": ["games and toys"],
}
CATEGORY_ALIASES = {
    alias: canonical for canonical, aliases in CATEGORY_GROUPS.items() for alias in aliases
}
CATEGORY_CAPITALIZATION = {
    "phone accessories": "Phone Accessories",
    "electric bicycles": "Electric Bicycles",
}
NUMBER_PATTERN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"


def text(value):
    """Normalize Unicode composition and whitespace without changing letter case."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(value))).strip()


def absent(value):
    return text(value).casefold() in MISSING


def category(value):
    value = text(value).replace("&", " and ")
    folded = text(value).casefold()
    if absent(value):
        return ""
    return CATEGORY_ALIASES.get(
        folded, CATEGORY_CAPITALIZATION.get(folded, folded[:1].upper() + folded[1:])
    )


def numeric(value):
    value = text(value)
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d*)?", value):
        value = value.replace(",", "")
    if not re.fullmatch(NUMBER_PATTERN, value):
        return None
    number = float(value)
    return number if pd.notna(number) and abs(number) != float("inf") else None


def parse_age(value):
    if absent(value):
        return None, "missing"
    cleaned = text(value).casefold()
    match = re.fullmatch(rf"({NUMBER_PATTERN})\s*(years?|months?|moths?)?", cleaned)
    if not match:
        return None, "unparsed_age"
    age = float(match[1])
    if not math.isfinite(age):
        return None, "nonfinite_age"
    unit = match[2] or "years"
    if unit.startswith(("month", "moth")):
        age /= 12
    if age < 0:
        return None, "negative_age"
    # Item types include antiques. No universal positive upper age establishes
    # invalidity, so ages >100 receive review flags rather than replacement.
    return age, "months_to_years" if unit.startswith(("month", "moth")) else "numeric_years"


def parse_condition(value):
    if absent(value):
        return None, "missing"
    cleaned = text(value).casefold()
    if cleaned in CONDITIONS:
        return CONDITIONS[cleaned], "assignment_condition_label"
    annotated = re.fullmatch(r"([1-5])\s*[—–-]\s*(.+)", cleaned)
    if annotated:
        if CONDITIONS.get(annotated[2]) == int(annotated[1]):
            return int(annotated[1]), "consistent_score_and_label"
        return None, "conflicting_condition_label"
    score = numeric(cleaned)
    if score is None:
        return None, "unparsed_condition"
    if not score.is_integer() or not 1 <= score <= 5:
        return None, "condition_outside_1_to_5"
    return int(score), "numeric_condition"


def parse_price(value):
    if absent(value):
        return None, "missing"
    price = numeric(value)
    if price is None:
        return None, "unparsed_price"
    if price < 0:
        return None, "negative_price"
    return price, "numeric_price"


def currency(value):
    if absent(value):
        return "", "missing"
    cleaned = text(value)
    if cleaned.casefold() == "dollar":
        return "USD", "project_convention_USD"
    if cleaned.upper() in CURRENCIES:
        return cleaned.upper(), "ISO_currency_code"
    if cleaned.casefold() in CURRENCY_ALIASES:
        return CURRENCY_ALIASES[cleaned.casefold()], "explicit_shekel_alias"
    # The generic word dollar alone does not establish a country's currency.
    return "", "ambiguous_currency"


def restore_malformed(row, table):
    """Recover only the two verified source structures, with strict suffix guards."""
    tokens = json.loads(row["unmapped_csv_fields"])
    headers = table["column_mapping"]
    names = [entry["integrated"] for entry in headers]
    if names == ["item_id", "title", "description", "category", "age", "condition", "price", "currency"]:
        reparsed = next(csv.reader([",".join(tokens)], skipinitialspace=True, strict=True))
        if len(reparsed) != len(names):
            raise ValueError("Quoted CSV recovery did not match its header")
        recovered = dict(zip(names, reparsed))
        method = "Reparse source quotes with skipinitialspace=True"
    elif names == CORE:
        # Commas were unquoted inside description. All five suffix fields must
        # pass validation before the middle tokens can be joined.
        recovered = dict(zip(names, tokens[:3] + [",".join(tokens[3:-5])] + tokens[-5:]))
        method = "Join unquoted description tokens before validated five-field suffix"
    else:
        raise ValueError(f"Unsupported malformed CSV structure: {names}")
    if recovered["item_id"] != row["item_id"] or text(recovered["title"]) != text(row["title"]):
        raise ValueError("Recovery changes a reliable prefix")
    if (parse_age(recovered["age"])[0] is None
            or parse_condition(recovered["condition"])[0] is None
            or parse_price(recovered["price"])[0] is None
            or currency(recovered["currency"])[0] == ""
            or absent(recovered["category"])):
        raise ValueError("Malformed CSV suffix is ambiguous; cannot recover automatically")
    return recovered, method


def missing_profile(frame):
    return {
        col: {"count": int(frame[col].map(absent).sum()),
              "percentage": round(100 * frame[col].map(absent).mean(), 4)}
        for col in frame.columns
    }


def load_cleaned(path):
    """Reload CSV identifiers as strings and numerical fields as nullable types."""
    frame = pd.read_csv(path, dtype="string", keep_default_na=False, na_filter=False,
                        encoding="utf-8")
    for field in ("age", "condition", "price"):
        values = [None if value == "" else float(value) for value in frame[field]]
        frame[field] = pd.array(values, dtype="Int64" if field == "condition" else "Float64")
    if not set(frame["review_required"]).issubset({"True", "False"}):
        raise ValueError("Invalid review_required serialization")
    frame["review_required"] = frame["review_required"].map({"True": True, "False": False})
    return frame


def duplicate_groups(frame, columns):
    groups = defaultdict(list)
    for index, row in frame.iterrows():
        groups[tuple(row[col] for col in columns)].append(int(index))
    return [indexes for indexes in groups.values() if len(indexes) > 1]


def outliers(frame, field, group_columns):
    """Tukey flags support data-quality review, with currency-specific prices."""
    findings, thresholds = [], []
    valid = frame[frame[field].notna()]
    valid = valid[valid[group_columns].apply(lambda r: all(str(v) != "" for v in r), axis=1)]
    for group, values in valid.groupby(group_columns, dropna=False, sort=True):
        if len(values) < 8:
            continue
        q1, q3 = values[field].quantile([0.25, 0.75])
        spread = q3 - q1
        if spread <= 0:
            continue
        low, high = q1 - 1.5 * spread, q3 + 1.5 * spread
        threshold = {"field": field, "group": list(group if isinstance(group, tuple) else (group,)),
                     "count": len(values), "q1": float(q1), "q3": float(q3),
                     "lower": float(low), "upper": float(high)}
        thresholds.append(threshold)
        for index, row in values[(values[field] < low) | (values[field] > high)].iterrows():
            context = " ".join((row["title"], row["description"])).casefold()
            if field == "age" and any(word in context for word in (
                "antique", "vintage", "19th", "edwardian", "pre1900", "1850", "1940",
            )):
                assessment = "Age plausibly relates to antique/vintage item; retain; estimate unverified"
            elif field == "price" and row["category"] == "Vehicles":
                assessment = "Vehicle price context; retain original asking price in original currency"
            elif field == "price" and any(word in context for word in (
                "piano", "guitar", "diamond", "sterling", "antique", "vintage",
            )):
                assessment = "Specialist/collectible context may explain price; retain; source amount unverified"
            else:
                assessment = "Heterogeneous item/context; insufficient evidence of error; retain for review"
            findings.append({"index": int(index), **threshold, "value": float(row[field]),
                             "assessment": assessment, "action": "retain",
                             "review_status": "automated_context_annotation",
                             "evidence_source": "title_description_keyword_screen",
                             "external_listing_verified": False})
    return findings, thresholds


def clean(directory, archive=None):
    directory = Path(directory)
    archive = Path(archive) if archive is not None else Path(os.environ.get(
        "PHASE1_ARCHIVE", str(directory / "sources/compressed-attachments-from-6084002 (1).zip")
    ))
    if not archive.is_file():
        raise FileNotFoundError("Original archive required; provide --archive or PHASE1_ARCHIVE")
    archive_hash_before = archive_digest(archive)
    raw_path = project_path(directory, "marketplace_raw.csv")
    raw_bytes = raw_path.read_bytes()
    raw_hash = hashlib.sha256(raw_bytes).hexdigest()
    source_summary = json.loads((directory / "integration_validation.json").read_text(encoding="utf-8"))
    if archive_hash_before != source_summary["input_archive_sha256"]:
        raise ValueError("Original archive differs from the Phase 1 source fingerprint")
    verified = json.loads((directory / "phase1_verification.json").read_text(encoding="utf-8"))
    if raw_hash != verified["dataset_sha256"]:
        raise ValueError("Raw dataset differs from the independently verified Phase 1 artifact")
    raw = pd.read_csv(raw_path, dtype="string", keep_default_na=False, na_filter=False, encoding="utf-8")
    if raw.duplicated(PROVENANCE).any():
        raise ValueError("Duplicate source observation keys")
    tables = {table["source_file"]: table for table in source_summary["input_inventory"]}
    if len(raw) != sum(table["rows"] for table in tables.values()):
        raise ValueError("Phase 1 source count disagrees with raw data")
    working = raw.copy()
    changes, issues, recoveries = [], defaultdict(set), []
    # Every core original value is carried into the cleaned artifact.
    for col in CORE:
        working["original_" + col] = raw[col]
    working["record_id"] = [
        hashlib.sha256(json.dumps([row[p] for p in PROVENANCE],
                                 ensure_ascii=False).encode("utf-8")).hexdigest()
        for row in raw.to_dict("records")
    ]

    def change(index, field, value, stage, reason, operation_type="normalization", evidence=""):
        old = working.at[index, field]
        old_text = "" if pd.isna(old) else str(old)
        new_text = "" if value is None or pd.isna(value) else str(value)
        if old_text != new_text:
            changes.append({"record_id": working.at[index, "record_id"], "row_index": index,
                            "student_id": raw.at[index, "source_student_id"],
                            "source_file": raw.at[index, "source_file"],
                            "source_row": raw.at[index, "source_row"], "field": field,
                            "before": old_text, "after": new_text, "stage": stage, "reason": reason,
                            "operation_type": operation_type, "evidence": evidence})
        working.at[index, field] = value

    corrections, recoveries, source_parse_evidence = interpret_sources(
        archive, raw, tables, restore_malformed
    )
    for index, (recovered, stage, reason, digest) in corrections.items():
        for field, value in recovered.items():
            change(index, field, value, stage, reason, "recovery",
                   f"Original archived CSV SHA-256 {digest}; physical source row {raw.at[index, 'source_row']}")
    restored_profile = missing_profile(working[raw.columns])
    source_categories = working["category"].copy()
    history_path = directory / "config/phase2_category_history.json"
    history = json.loads(history_path.read_text(encoding="utf-8"))
    if history["raw_sha256"] != raw_hash:
        raise ValueError("Category reversal history belongs to different raw data")
    previous_categories = {entry["record_id"]: entry["category"] for entry in history["records"]}
    if set(previous_categories) != set(working["record_id"]):
        raise ValueError("Category history does not cover the source observations exactly")

    # Strip/collapse whitespace and normalize Unicode composition, preserving text case.
    for index in working.index:
        for field in ("title", "description", "item_photo"):
            value = "" if absent(working.at[index, field]) else text(working.at[index, field])
            change(index, field, value, "text_representation", "NFC and whitespace normalization")
        change(index, "category", category(working.at[index, "category"]),
               "category_text_standardization",
               "Same category meaning: whitespace/NFC, capitalization, &/and, or explicit equivalent name form",
               evidence="Source category label only: " + repr(working.at[index, "category"]))
        curr, reason = currency(working.at[index, "currency"])
        if reason == "ambiguous_currency":
            issues[index].add("ambiguous_currency")
        change(index, "currency", curr,
               "currency_convention" if reason == "project_convention_USD" else "currency_format",
               reason, evidence=("Approved project convention; country currency not independently confirmed"
                                 if reason == "project_convention_USD" else "Original currency representation"))
    working["currency_resolution"] = [
        currency(raw.at[index, "currency"])[1] if not raw.at[index, "unmapped_csv_fields"]
        else currency(working.at[index, "currency"])[1] for index in raw.index
    ]
    categories_before_record_review = dict(sorted(working["category"].value_counts().to_dict().items()))
    record_category_changes = category_inferences(working)
    for event in record_category_changes:
        change(event["index"], "category", event["target"], "record_category_" + event["operation_type"],
               event["reason"], event["operation_type"],
               "High-confidence original title and description: " + event["title"] + " | " + event["description"])
    working["category_resolution"] = ["source_category_text_standardization"] * len(working)
    for event in record_category_changes:
        working.at[event["index"], "category_resolution"] = (
            "high_confidence_inference" if event["operation_type"] == "inference"
            else "source_evidence_reclassification"
        )

    numeric_decisions = {}
    for field in ("age", "condition", "price"):
        parsed = []
        reasons = Counter()
        parser = {"age": parse_age, "condition": parse_condition, "price": parse_price}[field]
        for index in working.index:
            value, reason = parser(working.at[index, field])
            reasons[reason] += 1
            if value is None and reason != "missing":
                issues[index].add(reason)
            operation = "invalid_value_exclusion" if value is None and reason != "missing" else "normalization"
            change(index, field, "" if value is None else str(value), "numeric_parse", reason, operation)
            parsed.append(value)
        working[field] = pd.array(parsed, dtype="Int64" if field == "condition" else "Float64")
        numeric_decisions[field] = dict(sorted(reasons.items()))

    working["global_item_id"] = [
        "" if absent(row["item_id"]) else row["source_student_id"] + ":" + row["item_id"]
        for row in working.to_dict("records")
    ]
    # Empty IDs stay empty. A record ID identifies an observation independently.
    for index in working.index:
        for field in CORE:
            value = working.at[index, field]
            if pd.isna(value) or absent(value):
                issues[index].add("missing_" + field)
        if pd.notna(working.at[index, "age"]) and working.at[index, "age"] > 100:
            issues[index].add("age_over_100_review")
        if pd.notna(working.at[index, "price"]) and working.at[index, "price"] == 0:
            issues[index].add("zero_price_review")

    observation_duplicates = duplicate_groups(
        raw, CORE
    )
    comparable = working[CORE].astype("string").fillna("")
    cleaned_duplicates = duplicate_groups(comparable, CORE)
    content_duplicates = duplicate_groups(comparable, [
        col for col in CORE if col not in {"item_id", "item_photo"}
    ])
    possible_listing_duplicates = duplicate_groups(comparable, ["title", "price", "currency"])
    for group in cleaned_duplicates:
        for index in group:
            issues[index].add("matching_item_attributes_review")
    for group in possible_listing_duplicates:
        for index in group:
            issues[index].add("matching_title_price_currency_review")

    price_outliers, price_thresholds = outliers(working, "price", ["category", "currency"])
    age_outliers, age_thresholds = outliers(working, "age", ["category"])
    for entry in price_outliers + age_outliers:
        issues[entry["index"]].add(entry["field"] + "_IQR_outlier_retained")
    coverage = (
        screening_coverage(working, "price", ["category", "currency"], price_thresholds)
        + screening_coverage(working, "age", ["category"], age_thresholds)
    )
    for entry in coverage:
        if entry["status"] in {"small_group", "zero_IQR", "missing_group_value"}:
            issues[entry["index"]].add(entry["field"] + "_IQR_not_screened_" + entry["status"])
    upload_dates = {
        entry["student_id"]: entry["selected_version"]["export_timestamp"][:10]
        for entry in source_summary["student_reconciliation"]
    }
    age_contexts = []
    for index, row in working.iterrows():
        context = age_context(
            row["title"], row["description"], None if pd.isna(row["age"]) else float(row["age"]),
            upload_dates[row["source_student_id"]],
        )
        context.update(index=int(index), record_id=row["record_id"],
                       student_id=row["source_student_id"], source_file=row["source_file"],
                       source_row=row["source_row"], title=row["title"])
        age_contexts.append(context)
        if context["action"] == "retain_age_and_flag":
            issues[index].add(context["status"])
    working["age_context_status"] = [entry["status"] for entry in age_contexts]
    focused_reviews = targeted_reviews(working)
    for entry in focused_reviews:
        issues[entry["index"]].add("targeted_source_review_retained")
    held_duplicates = suspected_duplicates(
        working, verified["image_associations"], source_summary["image_file_inventory"]
    )
    for group in held_duplicates:
        for record in group["records"]:
            index = working.index[working["record_id"] == record["record_id"]][0]
            issues[int(index)].add("suspected_duplicate_instructor_hold")

    # Carry all image uncertainties and shared bytes into Phase 2 review without
    # automatically changing associations based solely on matching filenames.
    image_index = {tuple(row[p] for p in PROVENANCE): i for i, row in raw.iterrows()}
    for entry in verified["image_associations"]:
        index = image_index[tuple(str(entry[p]) for p in PROVENANCE)]
        if entry["status"] != "relative_path":
            issues[index].add("image_link_review")
    for group in verified["records_sharing_image_bytes"]:
        for record in group:
            for index in raw.index[
                (raw["source_student_id"] == record["student_id"])
                & (raw["source_row"] == record["source_row"])
            ]:
                issues[index].add("shared_image_bytes_review")
    working["quality_flags"] = [";".join(sorted(issues[i])) for i in working.index]
    working["review_required"] = [bool(issues[i]) for i in working.index]

    schema_exclusions = [
        {"column": col, "reason": reason, "populated_records": int(raw[col].ne("").sum()),
         "source_students": sorted(raw.loc[raw[col].ne(""), "source_student_id"].unique()),
         "preserved_in": "marketplace_raw.csv, original submissions and integration_validation.json source inventory"}
        for col, reason in EXCLUDED_ANALYTICAL_COLUMNS.items() if col in raw
    ]
    working = working.drop(columns=list(EXCLUDED_ANALYTICAL_COLUMNS), errors="ignore")
    # Preserve prior numerical, duplicate and outlier decisions before applying
    # the separately approved category policy. EDA uses final categories below.
    consolidation = apply_approved_categories(working, directory, change)

    output = working.to_csv(index=False, encoding="utf-8", quoting=csv.QUOTE_ALL, lineterminator="\r\n")
    expected_reload = pd.read_csv(io.StringIO(output), dtype="string",
                                  keep_default_na=False, na_filter=False)
    saved = expected_reload
    valid_ids = working.loc[working["global_item_id"] != "", "global_item_id"]
    checks = {
        "raw_bytes_unchanged": raw_path.read_bytes() == raw_bytes,
        "all_observations_retained": len(raw) == len(working) == len(saved),
        "source_provenance_unchanged": saved[PROVENANCE].equals(raw[PROVENANCE]),
        "original_core_values_preserved": all(
            saved["original_" + field].equals(raw[field]) for field in CORE
        ),
        "original_item_ids_preserved": saved["item_id"].equals(raw["item_id"]),
        "unique_record_ids": working["record_id"].is_unique,
        "nonblank_global_keys_unique": valid_ids.is_unique,
        "missing_ids_not_fabricated": all(
            (raw.at[i, "item_id"] == "") == (working.at[i, "global_item_id"] == "")
            for i in raw.index
        ),
        "csv_all_values_roundtrip": saved[CORE].equals(
            working[CORE].astype("string").fillna("")
        ),
        "numeric_condition_in_range": working["condition"].dropna().between(1, 5).all(),
        "age_nonnegative_or_missing": working["age"].dropna().ge(0).all(),
        "price_nonnegative_or_missing": working["price"].dropna().ge(0).all(),
        "currency_codes_or_missing": set(working["currency"]) <= CURRENCIES | {""},
        "every_malformed_record_accounted": len(recoveries) == raw["unmapped_csv_fields"].ne("").sum(),
        "outliers_retained": all(working.at[e["index"], e["field"]] == e["value"]
                                for e in price_outliers + age_outliers),
        "retained_noncore_fields_preserved": all(
            saved[col].equals(raw[col]) for col in raw.columns
            if col not in CORE and col not in EXCLUDED_ANALYTICAL_COLUMNS
        ),
        "approved_source_only_columns_excluded": not set(EXCLUDED_ANALYTICAL_COLUMNS).intersection(saved.columns),
        "original_archive_unchanged": archive_digest(archive) == archive_hash_before,
        "all_repaired_source_rows_verified": sum(e["count"] for e in source_parse_evidence)
        == int(raw["source_student_id"].isin(["1210784", "1231100"]).sum()),
        "three_quote_artifacts_corrected_from_source": {
            event["source_row"] for event in changes if event["student_id"] == "1210784"
            and event["field"] == "description" and event["stage"] == "source_dialect_correction"
        } == {"2", "13", "16"},
        "all_numeric_values_finite": all(
            working[field].dropna().map(math.isfinite).all() for field in ("age", "condition", "price")
        ),
        "dollar_convention_exactly_applied": all(
            working.at[i, "currency"] == "USD"
            and working.at[i, "currency_resolution"] == "project_convention_USD"
            for i in raw.index[raw["currency"].str.strip().str.casefold() == "dollar"]
        ),
        "inference_preserves_missing_original_category": all(
            raw.at[event["index"], "category"] == ""
            and working.at[event["index"], "original_category"] == ""
            and working.at[event["index"], "category_resolution"] == "high_confidence_inference"
            for event in record_category_changes if event["operation_type"] == "inference"
        ),
        "preconsolidation_nonmissing_source_meanings_preserved": all(
            working.at[i, "previous_cleaned_category"] == category(source_categories[i])
            for i in working.index if not absent(source_categories[i])
        ),
        "only_approved_missing_category_inferred": [
            (e["student_id"], e["source_row"], e["target"]) for e in record_category_changes
        ] == [("1220352", "12", "Phone Accessories")],
        "preconsolidation_category_baseline_reproduced": all(
            working.at[i, "previous_cleaned_category"] == category(source_categories[i])
            for i in working.index
            if source_categories[i] in {"Bicycle", "Electric Bicycles", "Sports equipment"}
        ),
        "age_context_audit_complete": len(age_contexts) == len(working),
        "IQR_coverage_accounts_for_all_values": len(coverage) == 2 * len(working),
        "IQR_flags_agree_with_coverage": sum(e["status"] == "screened_outlier" for e in coverage)
        == len(price_outliers) + len(age_outliers),
        "six_held_duplicate_groups_preserved": len(held_duplicates) == 6
        and sum(len(group["records"]) for group in held_duplicates) == 12,
    }
    # Check the entire transformation ledger reconstructs every edited core field.
    replay = raw[CORE].copy()
    for event in changes:
        if str(replay.at[event["row_index"], event["field"]]) != event["before"]:
            raise AssertionError("Cleaning ledger has inconsistent before value")
        replay.at[event["row_index"], event["field"]] = event["after"]
    # Int64 serializes 4.0 as 4. Float64 serializes integral ages/prices with .0.
    for field in ("age", "condition", "price"):
        values = [None if value == "" else float(value) for value in replay[field]]
        replay[field] = pd.Series(
            pd.array(values, dtype="Int64" if field == "condition" else "Float64"),
            index=replay.index,
        ).astype("string").fillna("")
    checks["cleaning_ledger_replays_all_core_values"] = replay.equals(saved[CORE])
    if not all(checks.values()):
        raise AssertionError(f"Phase 2 validation failed: {checks}")
    write_text_if_changed(project_path(directory, "marketplace_cleaned.csv"), output)
    published = pd.read_csv(project_path(directory, "marketplace_cleaned.csv"), dtype="string",
                            keep_default_na=False, na_filter=False, encoding="utf-8")
    checks["published_csv_all_values_verified"] = published.equals(saved)
    if not checks["published_csv_all_values_verified"]:
        raise AssertionError("Published cleaned CSV differs from verified output")
    typed_reload = load_cleaned(project_path(directory, "marketplace_cleaned.csv"))
    checks["nullable_numeric_values_roundtrip"] = all(
        typed_reload[field].equals(working[field]) for field in ("age", "condition", "price")
    )
    if not checks["nullable_numeric_values_roundtrip"]:
        raise AssertionError("Nullable numeric reload differs")
    outlier_records = []
    for event in price_outliers + age_outliers:
        row = working.loc[event["index"]]
        outlier_records.append({
            **event, "record_id": row["record_id"], "student_id": row["source_student_id"],
            "source_row": row["source_row"], "title": row["title"],
            "category": row["category"], "currency": row["currency"],
            "unit": "years" if event["field"] == "age" else row["currency"],
        })
    age_review = [{
        "record_id": working.at[i, "record_id"], "student_id": working.at[i, "source_student_id"],
        "source_row": working.at[i, "source_row"], "age": float(working.at[i, "age"]),
        "title": working.at[i, "title"],
        "decision": "Retain positive age; antique/vintage context or estimate requires source review",
        "review_status": "automated_age_threshold_flag",
        "evidence_source": "source_numeric_age_over_100",
    } for i in working.index if "age_over_100_review" in issues[i]]
    zero_price_review = [{
        "record_id": working.at[i, "record_id"], "student_id": working.at[i, "source_student_id"],
        "source_row": working.at[i, "source_row"], "title": working.at[i, "title"],
        "description": working.at[i, "description"],
        "decision": (
            "Retain zero; source explicitly offers item free"
            if "free" in working.at[i, "description"].casefold()
            else "Retain zero pending source-price verification"
        ),
    } for i in working.index if "zero_price_review" in issues[i]]
    raw_ids = defaultdict(list)
    for i, row in raw.iterrows():
        if not absent(row["item_id"]):
            raw_ids[row["item_id"]].append(int(i))
    quality = {
        "raw_sha256": raw_hash,
        "cleaned_sha256": hashlib.sha256((project_path(directory, "marketplace_cleaned.csv")).read_bytes()).hexdigest(),
        "rows_before": len(raw), "rows_after": len(working),
        "cleaned_schema": list(saved.columns),
        "analytical_schema_exclusions": schema_exclusions,
        "original_archive_sha256": archive_hash_before,
        "source_csv_interpretation": source_parse_evidence,
        "source_quote_corrections": [
            e for e in changes if e["field"] == "description" and e["stage"] == "source_dialect_correction"
        ],
        "cleaned_reload_dtypes": {field: str(dtype) for field, dtype in typed_reload.dtypes.items()},
        "missing_raw_all_columns": missing_profile(raw),
        "missing_after_source_reconstruction": restored_profile,
        "missing_cleaned_all_columns": missing_profile(saved),
        "recovered_malformed_records": recoveries,
        "numeric_decision_counts": numeric_decisions,
        "operation_counts": {name: sum(e["operation_type"] == name for e in changes) for name in (
            "recovery", "normalization", "inference", "imputation", "invalid_value_exclusion", "approved_category_mapping"
        )},
        "operation_definitions": {
            "recovery": "Interpret existing source tokens using verified source schema/dialect",
            "normalization": "Standardize an existing value or apply an explicit project convention",
            "inference": "Assign a source-missing attribute from other source evidence; retain original blank",
            "imputation": "Estimate a missing value statistically; no such operations are performed",
            "invalid_value_exclusion": "Retain observation but withhold unsupported numeric value; preserve original",
            "approved_category_mapping": "Explicit user-approved allocation; previous_cleaned_category and original_category retained",
        },
        "category_policy": f"Final approved consolidation: {consolidation['changed_records']} category changes, {consolidation['final_category_count']} final categories; all other prior values and flags preserved",
        "category_consolidation": consolidation,
        "category_frequencies": dict(sorted(working["category"].value_counts().to_dict().items())),
        "category_record_reclassifications": record_category_changes,
        "category_counts_before_record_review": categories_before_record_review,
        "category_changes_from_raw": int((saved["category"] != raw["category"]).sum()),
        "category_history_baseline_sha256": history["previous_cleaned_sha256"],
        "category_standardizations_retained": [
            {"source_category": before, "standardized_category": after, "count": count,
             "reason": "Equivalent category name: spelling/plural, case, whitespace, Unicode or &/and"}
            for (before, after), count in sorted(Counter(
                (source_categories[i], working.at[i, "previous_cleaned_category"]) for i in working.index
                if not absent(source_categories[i]) and source_categories[i] != working.at[i, "previous_cleaned_category"]
            ).items())
        ],
        "category_reversal_audit": [
            {"record_id": working.at[i, "record_id"], "student_id": raw.at[i, "source_student_id"],
             "source_file": raw.at[i, "source_file"], "source_row": raw.at[i, "source_row"],
             "original_raw_category": raw.at[i, "category"],
             "interpreted_source_category": source_categories[i],
             "previous_cleaned_category": previous_categories[working.at[i, "record_id"]],
             "category": working.at[i, "previous_cleaned_category"],
             "final_category": working.at[i, "category"],
             "semantic_reclassification_reverted": (
                 not absent(source_categories[i])
                 and category(previous_categories[working.at[i, "record_id"]]) != category(source_categories[i])
             ),
             "changed_from_previous": previous_categories[working.at[i, "record_id"]] != working.at[i, "previous_cleaned_category"]}
            for i in working.index
        ],
        "currency_project_assumptions": [
            {"record_id": working.at[i, "record_id"], "student_id": raw.at[i, "source_student_id"],
             "source_file": raw.at[i, "source_file"], "source_row": raw.at[i, "source_row"],
             "original_currency": raw.at[i, "currency"], "currency": working.at[i, "currency"],
             "method": "approved_project_convention", "independently_confirmed": False}
            for i in raw.index[raw["currency"].str.strip().str.casefold() == "dollar"]
        ],
        "reviewed_previous_phase2_baseline": {
            "cleaned_sha256": "f55cba16eff18bb2cbd16e8d7d33d001e0050b242d98570f2f85dd8c6d1e4e9d",
            "rows": 1801, "missing_age": 385, "missing_price": 33, "missing_condition": 21,
            "missing_category": 1, "missing_currency": 45,
            "price_IQR_flags": 162, "age_IQR_flags": 156,
            "note": "Fixed review baseline for comparison only; it does not determine new results",
        },
        "category_crosswalk": {
            value: category(value) for value in sorted(set(raw["category"]) | {
                recovery["recovered"]["category"] for recovery in recoveries
            })
        },
        "currency_crosswalk": {value: currency(value) for value in sorted(set(raw["currency"]))},
        "raw_exact_core_duplicate_groups": observation_duplicates,
        "cleaned_exact_core_duplicate_groups": cleaned_duplicates,
        "cleaned_content_duplicate_groups_without_id_and_image": content_duplicates,
        "possible_listing_duplicates_title_price_currency": possible_listing_duplicates,
        "suspected_duplicate_groups_on_hold": held_duplicates,
        "duplicate_policy": "Retain observations; matching attributes/shared bytes do not prove duplicate physical items",
        "raw_duplicate_id_groups": {identifier: indexes for identifier, indexes in raw_ids.items() if len(indexes) > 1},
        "within_student_duplicate_keys": int(valid_ids.duplicated(keep=False).sum()),
        "missing_original_ids": int(raw["item_id"].map(absent).sum()),
        "flag_counts": dict(Counter(flag for flags in issues.values() for flag in flags)),
        "review_records": int(working["review_required"].sum()),
        "outlier_policy": {
            "rule": "1.5 IQR fences; groups require >=8 nonmissing values and positive IQR",
            "price_groups": ["previous_cleaned_category", "currency"], "age_groups": ["previous_cleaned_category"],
            "group_label_basis": "Stored category/group labels in screening evidence refer to the immutable pre-consolidation categories, not final EDA categories",
            "action": "Automated flags/context notes; completed source-context review only in targeted_source_reviews; retain all observations",
            "small_groups": "No IQR decision for groups below 8 or zero IQR",
            "age_absolute_review": ">100 years reviewed and retained; negative age invalid",
        },
        "outlier_thresholds": price_thresholds + age_thresholds,
        "outlier_investigations": outlier_records,
        "outlier_entry_status": "Automated contextual annotations; not individual listing verification",
        "IQR_screening_coverage": coverage,
        "IQR_coverage_counts": {
            field: dict(sorted(Counter(e["status"] for e in coverage if e["field"] == field).items()))
            for field in ("price", "age")
        },
        "targeted_source_reviews": focused_reviews,
        "age_context_assessments": age_contexts,
        "age_context_counts": dict(sorted(Counter(e["status"] for e in age_contexts).items())),
        "age_model_references": MODEL_REFERENCES,
        "age_over_100_investigations": age_review,
        "zero_price_investigations": zero_price_review,
        "tests": {name: "PASS" if bool(passed) else "FAIL" for name, passed in checks.items()},
        "rules": {
            "missing": sorted(MISSING), "imputation": "None",
            "numeric": "Explicit units, grouped thousands and plain numbers only; invalid/unparsed -> null with original retained",
            "currency": "ISO casing, NIS/Shekel/₪ -> ILS; dollar -> USD is an approved project assumption, not independent currency confirmation; no exchange rates",
            "condition": "Assignment 1 score/label equivalents; 9 invalid -> null; no rescaling",
            "text": "NFC composition, collapse whitespace, preserve title/description case",
            "categories": {"equivalent_names_only": CATEGORY_GROUPS,
                           "capitalization": CATEGORY_CAPITALIZATION,
                           "scope": "Text normalization followed by source-guarded approved_policy.json allocation; previous_cleaned_category preserves the validated baseline"},
            "images": "Preserve original references; retain Phase 1 candidates for manual verification",
        },
    }
    quality["category_semantic_reclassifications_reverted"] = sum(
        entry["semantic_reclassification_reverted"] for entry in quality["category_reversal_audit"]
    )
    quality["category_values_changed_from_previous"] = sum(
        entry["changed_from_previous"] for entry in quality["category_reversal_audit"]
    )
    write_text_if_changed(directory / "phase2_quality.json", json.dumps(
        quality, ensure_ascii=False, indent=2, sort_keys=True
    ) + "\n")
    write_text_if_changed(directory / "phase2_changes.csv",
                          pd.DataFrame(changes).to_csv(index=False, quoting=csv.QUOTE_ALL))
    write_text_if_changed(directory / "phase2_review.csv", working.loc[
        working["review_required"], ["record_id", *PROVENANCE, "item_id", "title", "category",
                                      "age", "condition", "price", "currency", "quality_flags"]
    ].to_csv(index=False, quoting=csv.QUOTE_ALL))
    write_summary(directory, quality)
    print(json.dumps({key: quality[key] for key in (
        "rows_before", "rows_after", "flag_counts", "review_records", "tests"
    )}, indent=2))
    return working, quality


def write_summary(directory, quality):
    lines = [
        "# Phase 2 data quality and cleaning decisions", "",
        "Assignment 2 Section 3 only. Every original observation is retained.", "",
        f"Observations before/after: {quality['rows_before']} / {quality['rows_after']}.",
        f"Raw SHA-256: {quality['raw_sha256']}.",
        f"Original archive SHA-256: {quality['original_archive_sha256']}.",
        "Original core values remain in original_* columns. Provenance and recovery metadata are preserved. "
        "The source-only link captions and unnamed author-signature column are excluded from the cleaned "
        "schema but remain unchanged in raw data, original submissions and the source inventory. "
        "The record ID identifies an observation, while a nonblank global item ID "
        "pairs student ID and original item ID. Missing IDs remain unassigned.", "",
        "## Approved policies and operation types", "",
        "- Final approved category policy consolidates redundant labels and explicitly identified records: "
        f"84 pre-consolidation categories become {quality['category_consolidation']['final_category_count']} final categories through {quality['category_consolidation']['changed_records']} record changes. "
        "Original raw values remain in original_category; previous_cleaned_category preserves the validated "
        "pre-consolidation value for every observation. config/category_decisions.json contains the "
        "source-guarded approved allocation and config/baseline_cleaned.csv is immutable evidence.",
        "- dollar -> USD is the approved project convention for ten source values. Original "
        "values and currency_resolution preserve this assumption. None of those ten currency "
        "identities has been independently confirmed. No exchange rates are applied.",
        "- Recovery interprets existing source tokens under a verified schema/dialect. Normalization "
        "standardizes an existing value or applies an explicit project convention. Inference "
        "assigns a source-missing attribute from other evidence. Imputation estimates a missing "
        "value; no imputation is performed. Unsupported condition 9 is excluded from the cleaned "
        "numeric field, with the original retained.",
        "- Missing ages, prices and condition values stay missing. Explicit month units convert "
        "to years. Properly grouped thousands separators are parsed. Non-finite numbers are rejected.",
        "- Suspected duplicates are strictly on hold. No records are removed, consolidated or "
        "merged, and conflicting condition/age values remain source-specific.", "",
        "| Operation | Changed cells |", "|---|---:|",
    ]
    lines += [f"| {name} | {count} |" for name, count in quality["operation_counts"].items()]
    lines += [
        "", "Counts represent ledger events; a field can have source recovery followed by normalization.",
        "The ledger records before/after values, operation, source file/row, rule and evidence.",
        "", "## Complete source CSV verification", "",
    ]
    for entry in quality["source_csv_interpretation"]:
        lines.append(f"- Student {entry['student_id']}: all {entry['count']} observations verified "
                     f"against original archived bytes. SHA-256 {entry['sha256']}. "
                     f"Dialect {entry['dialect']}.")
    lines += [
        f"- Malformed records recovered: {len(quality['recovered_malformed_records'])}.",
        "- Student 1210784's entire CSV is parsed using skipinitialspace=True. Wrapper quotes "
        "are corrected in descriptions at rows 2, 13 and 16 using this source-specific dialect, "
        "without stripping quotation marks generically.",
        "- Student 1231100's unquoted description commas are reconstructed with the original "
        "prefix and five trailing fields. Full source token sequences and schemas are verified.",
        "", "## Missing values", "",
        "| Field | Raw count | Raw % | After source interpretation | Cleaned count | Cleaned % |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for field in quality["missing_raw_all_columns"]:
        before = quality["missing_raw_all_columns"][field]
        restored = quality["missing_after_source_reconstruction"][field]
        after = quality["missing_cleaned_all_columns"].get(field)
        lines.append(f"| {field} | {before['count']} | {before['percentage']} | "
                     f"{restored['count']} | " + (f"{after['count']} | {after['percentage']} |"
                     if after else "Excluded source-only column | N/A |"))
    lines += ["", "## Analytical schema exclusions", ""]
    lines += [f"- {entry['column']}: {entry['reason']}; {entry['populated_records']} populated records. "
              f"Preserved in {entry['preserved_in']}." for entry in quality["analytical_schema_exclusions"]]
    lines += [
        "", "Administrative blanks (e.g. worksheet names for CSVs) and empty malformed-token "
        "fields on regular rows are structural absences, not missing item characteristics.",
        "", "## Final approved category audit", "",
        f"Approved changes from the validated baseline: {quality['category_consolidation']['changed_records']} "
        f"({quality['category_consolidation']['changed_percent']:.2f}%). All unrelated cells and quality flags are unchanged.",
        f"Populated categories: {len([c for c in quality['category_frequencies'] if c])}. "
        f"Historical semantic reclassifications reverted before consolidation: {quality['category_semantic_reclassifications_reverted']}. "
        f"Historical reversal-stage changes: {quality['category_values_changed_from_previous']}.",
        "The immutable phase2_category_history.json captures all previous category choices and "
        "the superseded crosswalk solely for historical audit. It never determines new categories. "
        "The reversal audit covers every observation and uses source-interpreted category values, "
        "including the 24 reconstructed source rows.",
        "Exactly one missing category is inferred as Phone Accessories at student 1220352, "
        "source row 12. This existing label is supported by its explicit title and description. "
        "original_category stays blank; previous_cleaned_category retains Phone Accessories. "
        "Its final category is Electronic Device Accessories under the approved consolidation.",
        "The reversal count excludes this record because its category was originally missing. "
        "The pre-consolidation categories pass the original meaning-preservation check. "
        "Final approved changes are separately recorded in category_consolidation and the cleaning ledger.",
        "", "### Exact retained name standardizations", "",
        "| Source category | Standardized category | Observations |", "|---|---|---:|",
    ]
    lines += [
        f"| {e['source_category'].replace('|', '/')} | {e['standardized_category']} | {e['count']} |"
        for e in quality["category_standardizations_retained"]
    ]
    lines += ["", "### Updated category frequencies", "", "| Category | Count | Percentage |",
              "|---|---:|---:|"]
    for label, count in quality["category_frequencies"].items():
        lines.append(f"| {label or '(missing)'} | {count} | {100 * count / quality['rows_after']:.4f}% |")
    lines += [
        "", "## Contextual age assessment", "",
        "Age checks use the selected upload date as an upper bound on observation date, with "
        "a 0.5-year allowance for integer rounding. The release catalog is intentionally small, "
        "uses official primary sources, and is not a comprehensive model identification service.",
        "PS5 Slim earliest availability uses November 1, 2023 conservatively from Sony's "
        "month-level announcement. Four years by the October 2026 submission is a strong "
        "model/date contradiction. The age is retained and flagged; model identity or age may "
        "be wrong. The Galaxy A54's four-year estimate is compatible with rounding from "
        "its March 2023 introduction. Compatibility is not proof of an individual item's age.",
        "No universal positive age maximum is imposed. Historical descriptions can support "
        "plausibility, while unsupported high ages remain unverified.",
        "", "| Status | Records |", "|---|---:|",
    ]
    lines += [f"| {status} | {count} |" for status, count in quality["age_context_counts"].items()]
    lines += ["", "Primary model evidence:"]
    lines += [f"- {ref['model']}: {ref['url']} ({ref['evidence']})" for ref in quality["age_model_references"]]
    lines += [
        "", "## Outlier screening and source review", "",
        "Existing price/age flags and duplicate screening are preserved using previous_cleaned_category "
        "(plus currency for price). Historical screening entries retain those group labels explicitly; "
        "they are not final-category EDA summaries. Groups need at "
        "least eight nonmissing values and positive IQR. No currency conversion is applied.",
        "IQR findings have review_status=automated_context_annotation. Their keyword-based "
        "notes are screening evidence, not completed individual source verification.",
        "", "| Screening status | Price | Age |", "|---|---:|---:|",
    ]
    statuses = sorted(set().union(*(counts for counts in quality["IQR_coverage_counts"].values())))
    for status in statuses:
        lines.append(f"| {status} | {quality['IQR_coverage_counts']['price'].get(status, 0)} | "
                     f"{quality['IQR_coverage_counts']['age'].get(status, 0)} |")
    lines += [
        "", "Every record/field receives a coverage entry, including exclusions and zero-IQR "
        "groups. Small-group exclusion does not establish normality. All values are retained.",
        "Selected source-context reviews below are explicitly distinguished from automated notes. "
        "They verify what the submission says, not authenticity or live marketplace listings.",
    ]
    for entry in quality["targeted_source_reviews"]:
        lines.append(f"- {entry['student_id']} row {entry['source_row']}, {entry['field']} "
                     f"{entry['value']} {entry['unit']}: {entry['assessment']} "
                     f"Status {entry['review_status']}; decision retain.")
    lines += [
        "- The zero-price cooker is retained because its description explicitly says it is free.",
        "", "## Suspected listings pending instructor", "",
        "Six reviewed groups are retained with all conflicting source values. Image-byte "
        "comparisons come from the machine-computed Phase 1 SHA-256 inventory. Visual "
        "observations supplied by the reviewer are separately attributed. Different hashes "
        "do not disprove a shared photograph. Physical-item identity is unconfirmed.",
    ]
    for group in quality["suspected_duplicate_groups_on_hold"]:
        lines.append(f"- {group['group']}: {group['assessment']}; "
                     f"identical image bytes={group['verified_technical_evidence']['identical_image_bytes']}. "
                     f"Reviewer evidence: {group['reviewer_supplied_visual_observation']} "
                     f"Conflicting fields: {', '.join(group['conflicting_fields'])}. HOLD.")
    lines += [
        "", f"Exact raw core-record duplicate groups: {len(quality['raw_exact_core_duplicate_groups'])}. "
        f"Exact cleaned content groups excluding IDs/photos: "
        f"{len(quality['cleaned_content_duplicate_groups_without_id_and_image'])}.",
        "", "## Validation and reproducibility", "",
    ]
    lines += [f"- {name}: {result}" for name, result in quality["tests"].items()]
    lines += [
        "", "Run python scripts/clean_marketplace.py --archive relative/path/to/submissions.zip. "
        "The supplied project-relative default or PHASE1_ARCHIVE can also locate the source.",
        "Run python -m unittest -v test_phase1.py test_phase2.py. The saved notebook outputs "
        "record regression outcomes. The cleaning entry point validates its outputs but does "
        "not recursively invoke the regression suite.",
        "Run the complete project with python scripts/run_project.py, or Phase 2 only using "
        "python scripts/clean_marketplace.py --project-dir . The notebook checks original archive/raw hashes and identical bytes across "
        "repeat cleaning runs. load_cleaned restores nullable numeric dtypes from CSV.",
        "", "## Remaining uncertainty and comparison baseline", "",
        "Prices, ages, authenticity, image correspondence and suspected listing identity remain "
        "unconfirmed except where explicitly supported. The dollar convention is a project "
        "decision. Only the explicit approved category allocation supersedes student category choices. "
        "Unverified values are retained, not silently corrected.",
        "The reviewed baseline had 385 missing ages, 33 missing prices, 21 missing conditions, "
        "one missing category, 45 missing currencies, 162 price flags and 156 age flags. "
        "Recomputed values above follow the approved changes and are not forced to match that baseline.",
        "The JSON includes per-column missing profiles, full crosswalks, every screening/exclusion "
        "record, all source-context evidence and held duplicate groups. The CSV ledger traces "
        "each material change. phase2_review.csv identifies unresolved and flagged records.",
        "", f"Raw CSV SHA-256: {quality['raw_sha256']}.",
        f"Cleaned CSV SHA-256: {quality['cleaned_sha256']}.", "",
    ]
    write_text_if_changed(directory / "PHASE_2.md", chr(10).join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path("."))
    parser.add_argument("--archive", type=Path, help="Original submission ZIP; defaults to PHASE1_ARCHIVE or supplied relative location")
    args = parser.parse_args()
    clean(args.project_dir, args.archive)

