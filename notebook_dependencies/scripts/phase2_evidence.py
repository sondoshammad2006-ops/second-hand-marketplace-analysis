"""Source evidence and approved review policies for the Phase 2 revision."""
import csv
import hashlib
import io
import json
import re
from collections import Counter
from datetime import date
from zipfile import ZipFile
import pandas as pd

# The only authorized product-based category assignment is a source-missing value.
MODEL_REFERENCES = [
    {
        "pattern": r"\b(?:playstation|ps)\s*5\s+slim\b",
        "model": "PS5 Slim", "available_not_before": "2023-11-01", "precision": "month",
        "url": "https://blog.playstation.com/2023/10/10/new-look-for-ps5-console-this-holiday-season/",
        "evidence": "Sony announced availability starting November 2023; use first day conservatively.",
    },
    {
        "pattern": r"\b(?:galaxy|samsung\s+galaxy)\s*a54\b",
        "model": "Samsung Galaxy A54", "available_not_before": "2023-03-15", "precision": "announcement",
        "url": "https://news.samsung.com/global/the-samsung-galaxy-a54-5g-and-galaxy-a34-5g-awesome-experiences-for-all",
        "evidence": "Samsung announced A54 on March 15, 2023; this is a conservative earliest bound.",
    },
]
DUPLICATE_GROUPS = [
    ("treadmill", [("1221137", "10"), ("1230197", "3")], "potential_unconfirmed",
     "Reviewer reports different photographs; same title/price and compatible descriptions."),
    ("padel_racket", [("1231286", "12"), ("1221682", "4")], "potential_unconfirmed",
     "Reviewer reports different photographs of the same model; common physical item unconfirmed."),
    ("sharp_washing_machine", [("1220782", "5"), ("1212974", "10")], "highly_likely_listing",
     "Reviewer reports the same real-life product photo; file hashes differ."),
    ("fossil_watch", [("1211312", "3"), ("1230011", "4")], "highly_likely_listing",
     "Reviewer reports the same real-life photo and distinctive additional straps; file hashes differ."),
    ("sofa", [("1220588", "16"), ("1230746", "4")], "strong_potential_listing",
     "Reviewer identifies the same sofa photograph; machine-computed image bytes also match."),
    ("bmw", [("1230100", "8"), ("1230746", "11")], "highly_likely_listing",
     "Reviewer identifies the same car/listing photograph and suggests OpenSooq origin; exact listing URL unconfirmed."),
]
TARGETED_REVIEWS = [
    ("1230746", "12", "price", 800000, "unverified_high_value_scope",
     "Source says chicken farm 2000m with heating system. This may price an agricultural property/business; sale scope, ownership, units and amount are unconfirmed. No evidence permits replacing the source price."),
    ("1230696", "6", "price", 135000, "plausible_specialist_value_unverified",
     "Title identifies a vintage 1954 Fender Stratocaster; description lists originality and replaced parts. Collectible context can explain a high USD amount, but authenticity and asking price are unverified."),
    ("1230567", "5", "price", 79000, "plausible_specialist_value_unverified",
     "Description identifies a Fazioli F183 grand piano, model year 2000. Specialist instrument context supports plausibility; the asking price is not independently authenticated."),
    ("1220257", "11", "price", 450000, "currency_sensitive_value_unverified",
     "Source currency is IQD. A large nominal IQD amount cannot be compared directly with USD/ILS. Retain without currency conversion or an invented correction."),
    ("1230482", "4", "age", 216, "historically_plausible_unverified",
     "Source explicitly describes an early-19th-century wooden box. 216 years in the 2026 collection period is compatible with that description; manufacture date is unverified."),
    ("1230099", "2", "age", 150, "uncertain_historical_age",
     "Source identifies a large red copper teapot. The item type does not establish manufacture date. Retain 150 as an unverified source estimate requiring stronger evidence."),
]


def archive_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def csv_rows(data, skipinitialspace):
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""),
                        skipinitialspace=skipinitialspace, strict=True)
    result = {}
    while True:
        start = reader.line_num + 1
        values = next(reader, None)
        if values is None:
            return result
        result[start] = values


def interpret_sources(archive, raw, tables, restore):
    """Validate both complete source CSVs, not only their ragged rows."""
    corrections, recoveries, evidence = {}, [], []
    with ZipFile(archive) as export:
        for student in ("1210784", "1231100"):
            candidates = raw.loc[raw["source_student_id"] == student]
            if candidates.empty:
                continue
            paths = candidates["source_file"].unique()
            if len(paths) != 1:
                raise ValueError(f"Multiple selected CSVs for {student}")
            path = paths[0]
            table = tables[path]
            outer, inner = path.split("!/", 1)
            with ZipFile(io.BytesIO(export.read(outer))) as submission:
                data = submission.read(inner)
            digest = hashlib.sha256(data).hexdigest()
            if digest != table["source_file_sha256"]:
                raise ValueError(f"Original selected CSV hash mismatch: {path}")
            default = csv_rows(data, False)
            interpreted = csv_rows(data, student == "1210784")
            names = [m["integrated"] for m in table["column_mapping"]]
            validated = []
            for index, row in candidates.iterrows():
                line = int(row["source_row"])
                tokens = default[line]
                if row["unmapped_csv_fields"]:
                    if json.loads(row["unmapped_csv_fields"]) != tokens:
                        raise ValueError(f"Raw tokens differ from source at {path}:{line}")
                    recovered, method = restore(row, table)
                    expected = interpreted[line]
                    if student == "1231100":
                        expected = tokens[:3] + [",".join(tokens[3:-5])] + tokens[-5:]
                    if [recovered[n] for n in names] != expected:
                        raise ValueError("Malformed field assignment differs from complete source parse")
                    corrections[int(index)] = (recovered, "source_reconstruction", method, digest)
                    recoveries.append({"student_id": student, "source_row": str(line),
                                       "source_file": path, "source_sha256": digest,
                                       "method": method, "recovered": recovered})
                else:
                    for mapping in table["column_mapping"]:
                        expected = tokens[mapping["position"] - 1]
                        if row[mapping["integrated"]] != expected:
                            raise ValueError("Regular raw row differs from original token sequence")
                    if student == "1210784":
                        values = interpreted[line]
                        if len(values) != len(names):
                            raise ValueError("Source CSV dialect produced incorrect field count")
                        corrected = dict(zip(names, values))
                        corrections[int(index)] = (
                            corrected, "source_dialect_correction",
                            "Original CSV parsed with skipinitialspace=True; quotes are CSV syntax",
                            digest,
                        )
                validated.append(str(line))
            material = {line for line, values in default.items()
                        if line > table["header_row"] and any(v.strip() for v in values)}
            if material != {int(line) for line in validated}:
                raise ValueError("Complete source CSV observation coverage failed")
            evidence.append({
                "student_id": student, "source_file": path, "sha256": digest,
                "validated_rows": validated, "count": len(validated),
                "dialect": {"encoding": "utf-8-sig", "delimiter": ",",
                            "skipinitialspace": student == "1210784"},
                "status": "all_original_rows_and_field_assignments_verified",
            })
    return corrections, recoveries, evidence


def category_inferences(frame):
    selected = frame[(frame["source_student_id"] == "1220352") & (frame["source_row"] == "12")]
    if len(selected) != 1:
        raise ValueError("Expected one approved missing phone-case source record")
    index = int(selected.index[0])
    row = selected.iloc[0]
    if row["title"] != "Used iPhone 15 Pro Max Phone Case" or "protective case" not in row["description"]:
        raise ValueError("Phone-case inference evidence changed")
    if row["category"] != "":
        raise ValueError("Inference is authorized only for the original missing category")
    return [{
        "index": index, "target": "Phone Accessories", "before": "",
        "reason": "Approved high-confidence inference from explicit protective phone-case title and description",
        "operation_type": "inference", "confidence": "high",
        "evidence_source": "original_title_and_description",
        "title": row["title"], "description": row["description"],
        "student_id": "1220352", "source_row": "12",
    }]


def age_context(title, description, age, observed):
    if age is None:
        return {"status": "missing", "evidence_source": "source_age", "action": "retain_missing"}
    for model in MODEL_REFERENCES:
        if re.search(model["pattern"], title, re.I):
            max_age = (date.fromisoformat(observed) - date.fromisoformat(
                model["available_not_before"])).days / 365.2425
            # Approximate source ages can be rounded to the nearest year.
            if age > max_age + 0.5:
                status = "strong_model_date_contradiction"
            elif age > max_age:
                status = "rounding_compatible_unverified"
            else:
                status = "model_upper_bound_compatible_unverified"
            return {"status": status, "model": model["model"], "reported_age": age,
                    "earliest_availability": model["available_not_before"], "observation_upper_bound": observed,
                    "maximum_elapsed_years": max_age, "rounding_tolerance_years": 0.5,
                    "evidence_source": model["url"], "evidence": model["evidence"],
                    "action": "retain_age_and_flag" if status.startswith("strong") else "retain"}
    if age > 50 and re.search(r"\b(?:smartphone|iphone|ipad|galaxy|tablet)\b", title, re.I):
        return {"status": "strongly_implausible_modern_mobile_age", "action": "retain_age_and_flag",
                "evidence_source": "product_type_screening_heuristic",
                "evidence": "Modern mobile-device identity with age over 50; model-specific proof still required."}
    if age > 100:
        historical = bool(re.search(r"antique|19th|edwardian|pre.?1900|1850|1911", title + " " + description, re.I))
        return {"status": "historically_plausible_unverified" if historical else "unverified_high_age",
                "evidence_source": "original_title_and_description", "action": "retain_for_review"}
    return {"status": "unverified_source_estimate", "evidence_source": "source_age", "action": "retain"}


def screening_coverage(frame, field, columns, thresholds):
    eligible = {tuple(t["group"]): t for t in thresholds}
    sizes = Counter(
        tuple(row[c] for c in columns) for _, row in frame[frame[field].notna()].iterrows()
        if all(row[c] != "" for c in columns)
    )
    rows = []
    for index, row in frame.iterrows():
        group = tuple(row[c] for c in columns)
        if pd.isna(row[field]):
            status = "missing_numeric_value"
        elif any(value == "" for value in group):
            status = "missing_group_value"
        elif sizes[group] < 8:
            status = "small_group"
        elif group not in eligible:
            status = "zero_IQR"
        else:
            threshold = eligible[group]
            status = "screened_outlier" if row[field] < threshold["lower"] or row[field] > threshold["upper"] else "screened_within_fences"
        rows.append({"index": int(index), "record_id": row["record_id"], "field": field,
                     "group": list(group), "group_valid_count": sizes.get(group, 0), "status": status,
                     "source_file": row["source_file"], "source_row": row["source_row"],
                     "student_id": row["source_student_id"]})
    return rows


def targeted_reviews(frame):
    results = []
    for student, line, field, expected, status, note in TARGETED_REVIEWS:
        selected = frame[(frame["source_student_id"] == student) & (frame["source_row"] == line)]
        if len(selected) != 1:
            raise ValueError("Targeted review source record is ambiguous")
        index = int(selected.index[0])
        row = selected.iloc[0]
        if row[field] != expected:
            raise ValueError(f"Source amount changed for targeted review {student}:{line}")
        results.append({
            "index": index, "record_id": row["record_id"], "student_id": student,
            "source_file": row["source_file"], "source_row": line, "field": field,
            "value": expected, "currency": row["currency"],
            "unit": "years" if field == "age" else row["currency"], "title": row["title"],
            "description": row["description"], "assessment": note, "classification": status,
            "review_status": "source_context_review_completed",
            "evidence_source": "selected_submission_title_description_and_currency",
            "external_listing_verified": False, "action": "retain",
        })
    return results


def resolve_image_hash(image, image_inventory):
    """Resolve one candidate's hash; absent/ambiguous evidence remains unknown."""
    candidates = image.get("candidate_files", [])
    if len(candidates) != 1:
        return None
    return image_inventory.get(candidates[0], {}).get("sha256") or image.get("sha256")


def suspected_duplicates(frame, image_audit, image_inventory):
    images = {(e["source_student_id"], e["source_row"]): e for e in image_audit}
    groups = []
    for name, keys, confidence, reviewer in DUPLICATE_GROUPS:
        records = []
        for student, line in keys:
            selected = frame[(frame["source_student_id"] == student) & (frame["source_row"] == line)]
            if len(selected) != 1:
                raise ValueError(f"Held duplicate record missing or repeated: {student}:{line}")
            row = selected.iloc[0]
            image = images[(student, line)]
            records.append({
                field: (None if pd.isna(row[field]) else
                        row[field].item() if hasattr(row[field], "item") else row[field])
                for field in ["record_id", "source_student_id", "source_file", "source_sheet",
                              "source_row", "item_id", "title", "description", "category",
                              "age", "condition", "price", "currency"]
            } | {"image_sha256": resolve_image_hash(image, image_inventory),
                 "image_candidates": image["candidate_files"]})
        fields = ["title", "description", "age", "condition", "price", "currency", "category"]
        conflicts = {f: [r[f] for r in records] for f in fields if records[0][f] != records[1][f]}
        hashes = [record["image_sha256"] for record in records]
        groups.append({
            "group": name, "assessment": confidence, "records": records,
            "verified_technical_evidence": {
                "image_hash_source": "Phase 1 machine-computed SHA-256 inventory linked to original archive hash",
                "identical_image_bytes": hashes[0] == hashes[1] if all(hashes) else None,
                "same_price_and_currency": len({(r["price"], r["currency"]) for r in records}) == 1,
            },
            "reviewer_supplied_visual_observation": reviewer, "conflicting_fields": conflicts,
            "decision": "HOLD; retain every source record and conflicting value pending instructor",
            "physical_item_identity_confirmed": False,
        })
    return groups

