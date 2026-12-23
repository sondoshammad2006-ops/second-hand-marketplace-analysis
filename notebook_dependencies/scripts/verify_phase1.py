"""Verify the published dataset independently against original source cells."""
import argparse
import ast
import csv
import hashlib
import io
import json
import re
from datetime import datetime
from zipfile import ZipFile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from openpyxl import load_workbook
from submission_archive import members
from phase1_io import project_path


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def key(row):
    return row["source_file"], row["source_sheet"], str(row["source_row"])


def number(value):
    match = re.fullmatch(r"(?:item)?0*(\d+)", re.sub(r"[^a-z0-9]", "", value.casefold()))
    return int(match[1]) if match else None


def image_candidates(entry, files):
    reference = entry["reference"].strip().replace("\\", "/")
    name = PurePosixPath(reference).name
    stem = PurePosixPath(reference).stem
    if not reference or reference == "Picture":
        item = number(entry["item_id"])
        return "blank_or_placeholder", [
            p for p in files if item is not None and number(PurePosixPath(p).stem) == item
        ]
    rules = [
        ("extra_extension", lambda p: PurePosixPath(p).stem.casefold() == name.casefold()),
        ("extension_mismatch", lambda p: PurePosixPath(p).stem.casefold() == stem.casefold()),
        ("filename_format", lambda p: re.sub(r"[^a-z0-9]", "", PurePosixPath(p).stem.casefold())
         == re.sub(r"[^a-z0-9]", "", stem.casefold())),
        ("item_directory", lambda p: stem.casefold() in
         [part.casefold() for part in PurePosixPath(p).parts[:-1]]),
    ]
    for reason, predicate in rules:
        matches = [p for p in files if predicate(p)]
        if matches:
            return reason, matches
    return "unresolved_association", []


def source_rows(path, data, table):
    if path.lower().endswith(".csv"):
        encoding, delimiter = table["storage"].split(", delimiter ")
        reader = csv.reader(io.StringIO(data.decode(encoding), newline=""),
                            delimiter=ast.literal_eval(delimiter), strict=True)
        result = {}
        while True:
            line = reader.line_num + 1
            values = next(reader, None)
            if values is None:
                break
            result[line] = values
        return result
    workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=False)
    try:
        sheet = workbook[table["source_sheet"]]
        sheet.reset_dimensions()
        return dict(enumerate(sheet.values, 1))
    finally:
        workbook.close()


def verify(archive, directory):
    summary = json.loads((directory / "integration_validation.json").read_text(encoding="utf-8"))
    columns, rows = read_csv(project_path(directory, "marketplace_raw.csv"))
    _, reconciliation = read_csv(directory / "student_reconciliation.csv")
    checks = {}

    def check(name, passed):
        checks[name] = "PASS" if passed else "FAIL"

    with archive.open("rb") as handle:
        check("original_archive_hash",
              hashlib.file_digest(handle, "sha256").hexdigest() == summary["input_archive_sha256"])
    indexed = {key(row): row for row in rows}
    check("published_schema", columns == list(summary["output_columns_and_types"]))
    check("unique_source_locations", len(indexed) == len(rows))
    counts = Counter(row["source_student_id"] for row in rows)
    check("one_table_per_student", len(counts) == len(reconciliation) and all(
        len({(r["source_file"], r["source_sheet"]) for r in rows
             if r["source_student_id"] == student}) == 1 for student in counts
    ))
    check("reconciliation_matches", all(
        counts[entry["student_id"]] == int(entry["final_item_count"])
        and {r["source_file"] for r in rows if r["source_student_id"] == entry["student_id"]}
        == {p["source_file"] for p in json.loads(entry["included_source_files"])}
        for entry in reconciliation
    ))
    tables = {table["source_file"]: table for table in summary["input_inventory"]}
    # Independently check export chronology instead of trusting the selected
    # file paths in the reconciliation or accepting the expected row total.
    selection_errors = []
    with ZipFile(archive) as export:
        timestamps = {
            entry.filename: datetime(*entry.date_time).isoformat()
            for entry in export.infolist() if not entry.is_dir()
        }
        export_students = {path.split("/")[1] for path in timestamps}
        check("all_export_students_represented", set(counts) == export_students)
        for entry in summary["student_reconciliation"]:
            eligible = [
                version for version in entry["available_submission_versions"]
                if any(table.get("eligible", True) for table in version["tables"])
            ]
            latest = max(eligible, key=lambda version: (
                timestamps[version["attachment"]], version["attachment_id"]
            ))
            selected = entry["selected_version"]
            if (selected["attachment"] != latest["attachment"]
                    or selected["export_timestamp"] != timestamps[selected["attachment"]]):
                selection_errors.append(entry["student_id"])
            candidates = [table for table in latest["tables"] if table.get("eligible", True)]
            if len(candidates) > 1:
                with ZipFile(io.BytesIO(export.read(latest["attachment"]))) as upload:
                    dates = {
                        table["source_file"]: upload.getinfo(
                            table["source_file"].split("!/", 1)[1]
                        ).date_time for table in candidates
                    }
                    included = entry["included_source_files"][0]["source_file"]
                    if dates[included] != max(dates.values()):
                        selection_errors.append(entry["student_id"])
    check("independent_submission_chronology", not selection_errors)
    expected_keys, seen = set(), set()
    errors, malformed = [], []
    independent_counts = Counter()
    for path, data in members(archive, temp_dir=directory):
        if path not in tables:
            continue
        table = tables[path]
        seen.add(path)
        if hashlib.sha256(data).hexdigest() != table["source_file_sha256"]:
            errors.append({"file": path, "error": "hash mismatch"})
        for line, values in source_rows(path, data, table).items():
            if line <= table["header_row"] or line in table["student_signature_footer_rows"]:
                continue
            if not any(value is not None and str(value).strip() for value in values):
                continue
            location = (path, table["source_sheet"], str(line))
            expected_keys.add(location)
            independent_counts[table["student_id"]] += 1
            row = indexed.get(location)
            if row is None:
                errors.append({"source": location, "error": "missing observation"})
                continue
            ragged = line in table["ragged_csv_rows"]
            if ragged:
                if json.loads(row["unmapped_csv_fields"]) != list(values):
                    errors.append({"source": location, "error": "raw token mismatch"})
                malformed.append({"source": location, "student_id": table["student_id"]})
            description = next(
                m["position"] for m in table["column_mapping"] if m["integrated"] == "description"
            )
            for mapping in table["column_mapping"]:
                position = mapping["position"]
                expected = values[position - 1] if position <= len(values) else None
                if ragged and position >= description:
                    expected = None
                expected = "" if expected is None else str(expected)
                if row[mapping["integrated"]] != expected:
                    errors.append({"source": location, "field": mapping["integrated"],
                                   "expected": expected, "actual": row[mapping["integrated"]]})
    check("every_selected_source_read", seen == set(tables))
    check("source_rows_exactly_once", expected_keys == set(indexed))
    check("independent_source_counts", independent_counts == counts)
    check("source_cells_and_raw_tokens", not errors)
    check("malformed_record_coverage", len(malformed) == sum(
        bool(row.get("unmapped_csv_fields")) for row in rows
    ))
    check("expected_total_comparison", len(rows) == 1801)
    check("expected_distribution_comparison", Counter(counts.values()) == {15: 119, 16: 1})

    ids, scoped = defaultdict(list), defaultdict(list)
    missing = []
    for row in rows:
        location = {k: row[k] for k in (
            "source_student_id", "source_file", "source_sheet", "source_row"
        )}
        if not row["item_id"].strip():
            missing.append(location)
        else:
            ids[row["item_id"]].append(location)
            scoped[(row["source_student_id"], row["item_id"])].append(location)
    within = [
        {"student_id": student, "item_id": identifier, "records": records}
        for (student, identifier), records in scoped.items() if len(records) > 1
    ]
    cross = {identifier: records for identifier, records in ids.items()
             if len({r["source_student_id"] for r in records}) > 1}
    files = defaultdict(list)
    images = summary["image_file_inventory"]
    for path in images:
        files[path.split("/")[1]].append(path)
    associations, hashes = [], defaultdict(list)
    for entry in summary["image_checks"]:
        candidates = entry["candidates"]
        reason = entry["status"]
        if not candidates:
            reason, candidates = image_candidates(entry, files[entry["source_student_id"]])
        association = {**entry, "lookup_classification": reason, "candidate_files": candidates,
                       "visual_verification": "MANUAL REVIEW"}
        associations.append(association)
        if len(candidates) == 1:
            hashes[images[candidates[0]]["sha256"]].append({
                "student_id": entry["source_student_id"], "item_id": entry["item_id"],
                "source_row": entry["source_row"], "file": candidates[0],
            })
    check("image_audit_coverage", len(associations) == len(rows))
    check("image_references_preserved", all(
        indexed[key(entry)]["item_photo"] == entry["reference"] for entry in associations
    ))
    report = {
        "row_count": len(rows), "student_count": len(counts),
        "item_count_distribution": dict(Counter(counts.values())),
        "dataset_sha256": hashlib.sha256((project_path(directory, "marketplace_raw.csv")).read_bytes()).hexdigest(),
        "tests": checks, "source_comparison_errors": errors,
        "selection_verification_errors": selection_errors,
        "missing_item_ids": missing, "cross_student_duplicate_ids": cross,
        "within_student_duplicate_ids": within,
        "proposed_global_key": "Pair (student ID, original item ID); blank IDs unassigned",
        "global_key_collisions": within,
        "malformed_records": malformed,
        "image_lookup_counts": dict(Counter(a["lookup_classification"] for a in associations)),
        "image_associations": associations,
        "records_sharing_image_bytes": [r for r in hashes.values() if len(r) > 1],
    }
    (directory / "phase1_verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if any(status == "FAIL" for status in checks.values()):
        raise RuntimeError("Independent verification failed; see phase1_verification.json")
    print(f"Independent verification: {len(checks)} PASS; {len(rows)} observations")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    verify(args.archive, args.output_dir)
