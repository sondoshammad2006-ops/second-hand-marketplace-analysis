"""Integrate the ENCS5341 submission export and audit its original records."""
import argparse
import csv
import hashlib
import io
import json
import posixpath
import re
import zipfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path, PurePosixPath

import pandas as pd
from openpyxl import load_workbook
from PIL import Image

from submission_archive import members
from submission_selection import attachment_path, reconciliation_csv, select_submissions
from phase1_io import project_path, write_bytes_if_changed, write_text_if_changed

FIELDS = (
    "item_id", "item_photo", "title", "description", "category",
    "age", "condition", "price", "currency",
)
PROVENANCE = ("source_file", "source_sheet", "source_row", "source_student_id")
ALIASES = {
    "id": "item_id",
    "photo": "item_photo",
    "image": "item_photo",
    "image_file": "item_photo",
    "image_filename": "item_photo",
    "item_image": "item_photo",
    "item_photo_filename": "item_photo",
    "photo_filename": "item_photo",
    "descreption": "description",
    "age_year": "age",
    "age_years": "age",
    "approximate_age": "age",
    "approximate_age_years": "age",
    "condition_1_5": "condition",
    "condition1_5": "condition",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".avif"}
WINDOWS_1252_CSVS = {
    "1230926.csv", "1222148.csv", "1221419.csv", "1230448.csv", "1230827.csv",
}
RAGGED_FIELDS = "unmapped_csv_fields"
EXPECTED_STUDENTS = 120
EXPECTED_ITEMS = 119 * 15 + 16


def normalize_header(value):
    return re.sub(r"[\W_]+", "_", str(value).strip().lower()).strip("_")


def header_name(value, index):
    if value is None or not str(value).strip():
        return f"extra_unnamed_{index + 1}"
    name = normalize_header(value)
    return ALIASES.get(name, name) or f"extra_unnamed_{index + 1}"


def item_header(values):
    # Documentation sheets may have IDs or prices, but lack the item schema.
    names = {header_name(value, i) for i, value in enumerate(values)}
    return {"title", "category", "price"} <= names and len(names.intersection(FIELDS)) >= 6


def source_tables(path, data):
    if path.lower().endswith(".csv"):
        encoding = "utf-8-sig"
        if PurePosixPath(path).name in WINDOWS_1252_CSVS:
            # These CSVs contain Windows-1252 smart punctuation or accents.
            encoding = "cp1252"
        content = data.decode(encoding)
        if encoding == "cp1252" and content.encode(encoding) != data:
            raise ValueError(f"Encoding failed to round-trip: {path}")
        first_line = content.splitlines()[0]
        delimiter = max((",", ";", "\t"), key=first_line.count)
        reader = csv.reader(io.StringIO(content, newline=""), delimiter=delimiter, strict=True)
        rows = []
        while True:
            start_line = reader.line_num + 1
            try:
                values = next(reader)
            except StopIteration:
                break
            rows.append((start_line, values))
        yield "", rows, f"{encoding}, delimiter {delimiter!r}"
        return

    with load_excel(data) as book:
        for sheet in book.worksheets:
            # Some exporters omit cached worksheet dimensions.
            sheet.reset_dimensions()
            rows = list(enumerate(sheet.values, 1))
            yield sheet.title, rows, "Excel cell values (formulas as expressions)"


def load_excel(data):
    # Use a closing context manager because openpyxl workbooks own ZIP handles.
    return closing(load_workbook(io.BytesIO(data), read_only=True, data_only=False))


def student_id(path):
    match = re.match(r"compressed-attachments/([0-9]{7})/", path)
    if not match:
        raise ValueError(f"Unexpected submission export path: {path}")
    return match[1]


def nonblank(value):
    return value is not None and str(value).strip() != ""


def build_table(path, sheet, rows, storage, header_index):
    header_row, header = rows[header_index]
    material = []
    footers = []
    contributor = student_id(path)
    for number, row in rows[header_index + 1:]:
        populated = [value for value in row if nonblank(value)]
        if not populated:
            continue
        if len(populated) == 1 and re.fullmatch(
            rf"[^/]+/\s*{contributor}\s*/\s*SEC\s+\d+\s*", str(populated[0])
        ):
            footers.append(number)
            continue
        material.append((number, row))
    skipped = [n for n, r in rows[header_index + 1:] if not any(map(nonblank, r))]
    is_csv = path.lower().endswith(".csv")
    ragged = {n for n, row in material if is_csv and len(row) != len(header)}
    # Formatted Excel cells can extend past the last populated column. Width
    # mismatches in CSV are retained separately without guessing field alignment.
    width = max(
        (i + 1 for _, row in [(header_row, header)] + material
         for i, value in enumerate(row) if value is not None and not is_csv),
        default=0,
    ) if not is_csv else len(header)
    columns = []
    mappings = []
    detected_types = {}
    for index in range(width):
        original = header[index] if index < len(header) else None
        if not nonblank(original) and not any(
            index < len(row) and row[index] not in (None, "")
            for n, row in material if n not in ragged
        ):
            continue
        name = header_name(original, index)
        # Preserve colliding fields independently and expose the exception.
        if name in columns or name in (*PROVENANCE, RAGGED_FIELDS):
            name = f"extra_{name}_{index + 1}"
            while name in columns or name in PROVENANCE:
                name += "_"
        columns.append(name)
        mappings.append({"position": index + 1, "original": original, "integrated": name})
        detected_types[name] = dict(Counter(
            type(row[index]).__name__ if index < len(row) else "NoneType"
            for _, row in material
        ))

    records = []
    description_position = next(
        (m["position"] for m in mappings if m["integrated"] == "description"), 1
    )
    for row_number, row in material:
        # Item ID, image and title precede the unquoted description in both
        # affected sources. Preserve the complete token sequence for review.
        limit = description_position - 1 if row_number in ragged else len(row)
        record = {
            m["integrated"]: str(row[m["position"] - 1])
            if m["position"] <= min(limit, len(row)) and row[m["position"] - 1] is not None
            else ""
            for m in mappings
        }
        if row_number in ragged:
            record[RAGGED_FIELDS] = json.dumps(row, ensure_ascii=False)
        record.update(zip(PROVENANCE, (path, sheet, str(row_number), student_id(path))))
        records.append(record)

    inventory = {
        "source_file": path, "source_sheet": sheet, "student_id": student_id(path),
        "header_row": header_row, "rows": len(records), "storage": storage,
        "column_mapping": mappings, "source_python_types_by_column": detected_types,
        "missing_columns": sorted(set(FIELDS) - set(columns)),
        "extra_columns": sorted(set(columns) - set(FIELDS)),
        "preamble_rows": [n for n, row in rows[:header_index] if any(map(nonblank, row))],
        "student_signature_footer_rows": footers,
        "blank_or_whitespace_only_rows_after_header": skipped,
        "ragged_csv_rows": sorted(ragged),
        "original_source_rows": [
            {"row": number, "values": [
                {"type": type(value).__name__, "value": str(value) if value is not None else ""}
                for value in row
            ]}
            for number, row in material
        ],
    }
    return records, inventory


def image_metadata(data):
    digest = hashlib.sha256(data).hexdigest()
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            return {"sha256": digest, "format": image.format, "decode_error": None}
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        return {"sha256": digest, "format": None, "decode_error": str(error)}


def embedded_images(path, data):
    """Report workbook image assets without inferring which item they depict."""
    with zipfile.ZipFile(io.BytesIO(data)) as book:
        for name in book.namelist():
            if not name.startswith("xl/media/") or name.endswith("/"):
                continue
            try:
                metadata = image_metadata(book.read(name))
            except zipfile.BadZipFile as error:
                metadata = {"sha256": None, "format": None, "decode_error": str(error)}
            yield path + "!/" + name, metadata


def scan(archive, temp_dir):
    records, inventory, excluded = [], [], []
    images = {}
    embedded = {}
    seen = set()
    for path, data in members(archive, temp_dir=temp_dir):
        if path in seen:
            raise ValueError(f"Duplicate member path: {path}")
        seen.add(path)
        suffix = PurePosixPath(path).suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            images[path] = image_metadata(data)
            continue
        if suffix not in {".csv", ".xlsx"}:
            excluded.append({"path": path, "reason": "Non-table attachment"})
            continue
        if PurePosixPath(path).stem.lower().endswith("_ass0"):
            excluded.append({"path": path, "reason": "Dataset explicitly labeled Assignment 0"})
            continue
        if suffix == ".xlsx":
            embedded.update(embedded_images(path, data))
        for sheet, rows, storage in source_tables(path, data):
            headers = [i for i, (_, row) in enumerate(rows) if item_header(row)]
            if not headers:
                if sheet.lower() in {
                    "photos", "documentation", "sources", "instructions", "read me", "guide",
                } or PurePosixPath(path).stem.lower() == "sources":
                    excluded.append({
                        "path": path, "sheet": sheet, "reason": "Supporting documentation",
                    })
                    continue
                raise ValueError(f"Unrecognized table structure in {path} [{sheet}]")
            if len(headers) != 1:
                raise ValueError(f"Multiple potential headers in {path} [{sheet}]")
            items, details = build_table(path, sheet, rows, storage, headers[0])
            if not items:
                raise ValueError(f"No item rows in {path} [{sheet}]")
            records.extend(items)
            details["source_file_sha256"] = hashlib.sha256(data).hexdigest()
            inventory.append(details)
    if not records:
        raise ValueError("No Assignment 1 observations found in the archive")
    # The explicit AutoRecovered backup is excluded only after comparison
    # against the submitted original, including the mapped source types.
    for backup in list(inventory):
        path = backup["source_file"]
        if not path.lower().endswith("(autorecovered).xlsx"):
            continue
        original_name = PurePosixPath(path).name.lower().replace("(autorecovered)", "")
        originals = [
            table for table in inventory
            if table["student_id"] == backup["student_id"]
            and PurePosixPath(table["source_file"]).name.lower() == original_name
            and table["source_sheet"] == backup["source_sheet"]
        ]
        if len(originals) != 1:
            raise ValueError(f"Could not identify the original for backup: {path}")
        original = originals[0]
        compared = {
            table_path: [
                {k: v for k, v in record.items() if k not in PROVENANCE}
                for record in records if record["source_file"] == table_path
                and record["source_sheet"] == backup["source_sheet"]
            ]
            for table_path in (path, original["source_file"])
        }
        if (compared[path] != compared[original["source_file"]]
                or any(backup[key] != original[key]
                       for key in ("column_mapping", "source_python_types_by_column"))):
            raise ValueError(f"AutoRecovered backup differs from its original: {path}")
        backup["reason"] = "AutoRecovered backup with identical rows, headers and source type counts"
        backup["original_file"] = original["source_file"]
        excluded.append(backup)
        inventory.remove(backup)
        records = [
            record for record in records if record["source_file"] != path
            or record["source_sheet"] != backup["source_sheet"]
        ]
    return records, inventory, images, embedded, excluded


def location(row):
    return {key: row[key] for key in PROVENANCE}


def duplicate_groups(groups):
    return {key: rows for key, rows in groups.items() if len(rows) > 1}


def image_reference(row, candidates):
    raw = row["item_photo"]
    reference = raw.strip().replace("\\", "/")
    if not reference:
        return "missing_reference", []
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", reference):
        return "external_reference", []

    source = row["source_file"]
    expected = posixpath.normpath(posixpath.join(posixpath.dirname(source), reference))
    if expected in candidates:
        return "relative_path", [expected]
    matches = [p for p in candidates if p.casefold() == expected.casefold()]
    if matches:
        return ("case_insensitive_path" if len(matches) == 1 else "ambiguous"), matches

    # Search by name only within this student. Prefer the same attachment.
    basename = posixpath.basename(reference).casefold()
    matches = [p for p in candidates if posixpath.basename(p).casefold() == basename]
    strategy = "filename_fallback"
    if not matches and not PurePosixPath(basename).suffix:
        matches = [p for p in candidates if PurePosixPath(p).stem.casefold() == basename]
        strategy = "stem_fallback"

    attachment, marker, _ = source.rpartition("!/")
    if marker:
        matches = [p for p in matches if p.startswith(attachment + "!/")] or matches
    if not matches:
        return "file_not_found", []
    if len(matches) > 1:
        return "ambiguous", matches
    return strategy, matches


def audit(frame, images, inventory):
    by_student = defaultdict(list)
    filenames = defaultdict(list)
    hashes = defaultdict(list)
    for path, metadata in sorted(images.items()):
        by_student[student_id(path)].append(path)
        filenames[PurePosixPath(path).name.casefold()].append(path)
        hashes[metadata["sha256"]].append(path)

    ids, references, resolved, linked_hashes = (defaultdict(list) for _ in range(4))
    missing_ids, image_checks = [], []
    for row in frame.to_dict("records"):
        where = location(row)
        item_id = row["item_id"]
        if nonblank(item_id):
            ids[item_id].append(where)
        else:
            missing_ids.append(where)
        reference = row["item_photo"]
        if nonblank(reference):
            references[reference].append(where)
        status, matches = image_reference(row, by_student[row["source_student_id"]])
        check = {**where, "item_id": item_id, "reference": reference,
                 "status": status, "candidates": matches}
        if len(matches) == 1:
            path = matches[0]
            metadata = images[path]
            resolved[path].append(where)
            linked_hashes[metadata["sha256"]].append(where)
            check.update(metadata)
            if metadata["decode_error"]:
                check["status"] = "unreadable_image"
        image_checks.append(check)

    conflicting_ids = duplicate_groups(ids)
    repeated_links = duplicate_groups(resolved)
    repeated_content = duplicate_groups(linked_hashes)
    notes = defaultdict(set)

    def flag(rows, issue):
        for row in rows:
            notes[tuple(row[key] for key in PROVENANCE)].add(issue)

    flag(missing_ids, "missing_item_id")
    for rows in conflicting_ids.values():
        flag(rows, "duplicate_item_id")
    for rows in repeated_links.values():
        flag(rows, "same_resolved_image_path")
    for rows in repeated_content.values():
        flag(rows, "same_image_sha256")
    for check in image_checks:
        if check["status"] != "relative_path":
            flag([check], check["status"])
    for row in frame.to_dict("records"):
        if row.get(RAGGED_FIELDS):
            flag([row], "malformed_csv_field_alignment")

    tables_by_student = defaultdict(list)
    for table in inventory:
        tables_by_student[table["student_id"]].append(table["source_file"])
    repeated_submissions = {
        student: sorted(set(paths)) for student, paths in tables_by_student.items()
        if len(set(paths)) > 1
    }
    flag(
        [check for check in image_checks if check["source_student_id"] in repeated_submissions],
        "multiple_submission_files_for_student",
    )
    return {
        "missing_item_ids": missing_ids,
        "duplicate_item_ids": conflicting_ids,
        "image_status_counts": dict(Counter(check["status"] for check in image_checks)),
        "image_checks": image_checks,
        "duplicate_reference_text": duplicate_groups(references),
        "duplicate_resolved_image_paths": repeated_links,
        "duplicate_linked_image_hashes": repeated_content,
        "duplicate_archive_image_filenames": duplicate_groups(filenames),
        "duplicate_archive_image_hashes": duplicate_groups(hashes),
        "archive_image_decode_errors": {
            path: meta for path, meta in images.items() if meta["decode_error"]
        },
        "multiple_submission_files": repeated_submissions,
        "manual_review_records": [
            {**dict(zip(PROVENANCE, key)), "reasons": sorted(reasons)}
            for key, reasons in sorted(notes.items())
        ],
    }


def integrate(archive, output_dir):
    with archive.open("rb") as original:
        archive_hash = hashlib.file_digest(original, "sha256").hexdigest()
    candidates, candidate_tables, archive_images, archive_embedded, excluded = scan(archive, output_dir)
    records, inventory, reconciliation, image_attachments, attachment_count = select_submissions(
        archive, candidates, candidate_tables, excluded, PROVENANCE
    )
    images = {
        path: meta for path, meta in archive_images.items()
        if attachment_path(path) in image_attachments[student_id(path)]
    }
    embedded = {
        path: meta for path, meta in archive_embedded.items()
        if attachment_path(path) in image_attachments[student_id(path)]
    }
    extras = sorted(set().union(*(record.keys() for record in records)) - set(FIELDS + PROVENANCE))
    columns = [*FIELDS, *extras, *PROVENANCE]
    # CSV has no dtype metadata. Preserve original cell text and keep nulls/columns
    # absent in a source as empty fields. The inventory identifies absent columns.
    tables = defaultdict(list)
    for record in records:
        tables[(record["source_file"], record["source_sheet"])].append(record)
    frame = pd.concat(
        [pd.DataFrame(table, columns=columns, dtype="string") for table in tables.values()],
        ignore_index=True,
    ).fillna("")

    count = sum(table["rows"] for table in inventory)
    by_student = Counter(frame["source_student_id"])
    reconciled = {entry["student_id"]: entry["final_item_count"] for entry in reconciliation}
    count_distribution = dict(sorted(Counter(by_student.values()).items()))
    unusual_counts = [
        {
            "student_id": student, "item_count": total,
            "source_records": [
                {**location(row), "item_id": row["item_id"], "title": row["title"]}
                for row in records if row["source_student_id"] == student
            ],
        }
        for student, total in sorted(by_student.items()) if total != 15
    ]
    expected_matches = count == EXPECTED_ITEMS and count_distribution == {15: 119, 16: 1}
    categories = sorted({value for value in frame["category"] if nonblank(value)})
    details = audit(frame, images, inventory)
    all_images = images | embedded
    image_hash_groups = defaultdict(list)
    for path, meta in sorted(all_images.items()):
        if meta["sha256"]:
            image_hash_groups[meta["sha256"]].append(path)
    details["duplicate_image_hashes_including_embedded"] = duplicate_groups(image_hash_groups)
    invalid_links = {"missing_reference", "file_not_found", "external_reference", "ambiguous",
                     "unreadable_image"}
    output = project_path(output_dir, "marketplace_raw.csv")
    temp = output.with_suffix(".csv.tmp")
    try:
        frame.to_csv(temp, encoding="utf-8", index=False, lineterminator="\r\n",
                     quoting=csv.QUOTE_ALL)
        reloaded = pd.read_csv(
            temp, dtype="string", encoding="utf-8", keep_default_na=False, na_filter=False,
        )
        checks = {
            "input_coverage_and_row_count": count == len(records) == len(frame),
            "one_selected_table_per_student": len(inventory) == len(by_student),
            "student_counts_match_reconciliation": by_student == reconciled,
            "selected_and_excluded_rows_accounted_for": count + sum(
                entry["item_count"]
                for student in reconciliation for entry in student["excluded_files"]
                if entry["reason"].startswith((
                    "Superseded upload", "Equivalent alternate", "Same item IDs and titles",
                ))
            ) == len(candidates),
            "unique_provenance": not frame.duplicated(list(PROVENANCE)).any(),
            "standardized_schema": list(frame.columns) == columns and frame.columns.is_unique,
            "string_dtypes": all(str(dtype) == "string" for dtype in frame.dtypes),
            "source_cell_preservation": all(
                all(row[key] == value for key, value in record.items())
                for row, record in zip(frame.to_dict("records"), records, strict=True)
            ),
            "csv_reload_row_count": len(reloaded) == count,
            "csv_reload_schema": list(reloaded.columns) == columns,
            "csv_reload_all_values_and_dtypes": reloaded.equals(frame),
            "every_row_image_audited": len(details["image_checks"]) == count,
            "every_readable_image_hashed": all(
                meta["sha256"] or meta["decode_error"] for meta in all_images.values()
            ),
            "malformed_csv_rows_retained": sum(
                len(table["ragged_csv_rows"]) for table in inventory
            ) == sum(bool(row.get(RAGGED_FIELDS)) for row in records),
            "contributor_attribution_complete": all(
                row["source_student_id"] == student_id(row["source_file"]) for row in records
            ),
        }
        if not all(checks.values()):
            raise RuntimeError(f"Integration checks failed: {checks}")
        # An unchanged output can be open in a CSV viewer. Reuse it only after
        # exact byte comparison, then reload it below. Changed locked outputs
        # still raise an error rather than leaving stale results silently.
        verified_bytes = temp.read_bytes()
        write_bytes_if_changed(output, verified_bytes)
        saved = pd.read_csv(
            output, dtype="string", encoding="utf-8", keep_default_na=False, na_filter=False,
        )
        checks["final_csv_reload"] = saved.equals(frame)
        if not checks["final_csv_reload"]:
            raise RuntimeError("Final CSV changed after publishing")
    finally:
        temp.unlink(missing_ok=True)

    summary = {
        "input_archive": archive.name,
        "input_archive_sha256": archive_hash,
        "outer_attachments_verified": attachment_count,
        "selection_metadata": (
            "The outer ZIP entry timestamp is the export's upload-time proxy, with no timezone "
            "specified. All attachment IDs are unique and their ordering agrees with outer "
            "timestamps. Inner ZIP member timestamps rank files in the same upload. "
            "No separate LMS event log was supplied."
        ),
        "candidate_datasets": len(candidate_tables),
        "candidate_observations_before_source_selection": len(candidates),
        "observations_excluded_by_source_selection": len(candidates) - count,
        "input_datasets": len(tables),
        "input_files": len({path for path, _ in tables}),
        "contributing_student_ids": sorted(set(frame["source_student_id"])),
        "contributing_students": frame["source_student_id"].nunique(),
        "contributor_method": "Distinct seven-digit student directories in the submission export.",
        "observations_before_merge": count,
        "observations_after_merge": len(frame),
        "expected_contributing_students": EXPECTED_STUDENTS,
        "expected_observations": EXPECTED_ITEMS,
        "difference_from_expected_observations": count - EXPECTED_ITEMS,
        "student_item_count_distribution": count_distribution,
        "student_counts_other_than_15_with_source_rows": unusual_counts,
        "student_reconciliation": reconciliation,
        "output_columns_and_types": {name: str(dtype) for name, dtype in frame.dtypes.items()},
        "category_count": len(categories),
        "category_labels": categories,
        "category_method": "Distinct exact nonblank labels including original case and whitespace.",
        "observations_without_usable_category": sum(not nonblank(v) for v in frame["category"]),
        "image_files": len(images),
        "archive_image_files_before_selection": len(archive_images),
        "image_file_inventory": images,
        "embedded_image_assets": embedded,
        "tests": {name: "PASS" if passed else "FAIL" for name, passed in checks.items()},
        "data_checks": {
            "item_ids_complete": "PASS" if not details["missing_item_ids"] else "FAIL",
            "item_ids_globally_unique": "PASS" if not details["duplicate_item_ids"] else "FAIL",
            "all_image_references_resolvable": "PASS" if not invalid_links.intersection(
                details["image_status_counts"]
            ) else "FAIL",
            "all_images_at_exact_relative_paths": (
                "PASS" if set(details["image_status_counts"]) == {"relative_path"} else "FAIL"
            ),
            "all_canonical_columns_present": (
                "PASS" if not any(table["missing_columns"] for table in inventory) else "FAIL"
            ),
            "all_csv_records_match_header_width": (
                "PASS" if not any(table["ragged_csv_rows"] for table in inventory) else "FAIL"
            ),
            "all_image_assets_readable": (
                "PASS" if not any(meta["decode_error"] for meta in all_images.values()) else "FAIL"
            ),
            "expected_contributing_students": "PASS" if len(by_student) == EXPECTED_STUDENTS else "FAIL",
            "expected_observation_count_and_distribution": "PASS" if expected_matches else "FAIL",
            "visual_image_item_match": "MANUAL",
            "physical_item_duplicate_confirmation": "MANUAL",
            "embedded_image_item_associations": "MANUAL" if embedded else "PASS",
        },
        "input_inventory": inventory,
        "all_candidate_tables_before_source_selection": candidate_tables,
        "excluded_members_and_sheets": excluded,
        **details,
    }
    write_text_if_changed(
        output_dir / "integration_validation.json",
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    )
    reconciliation_text = pd.DataFrame(reconciliation_csv(reconciliation)).to_csv(
        index=False,
        quoting=csv.QUOTE_ALL,
    )
    write_text_if_changed(output_dir / "student_reconciliation.csv", reconciliation_text)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original submission export ZIP")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    if not args.archive.is_file():
        parser.error(f"Submission archive not found: {args.archive}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = integrate(args.archive, args.output_dir)
    from verify_phase1 import verify
    from phase1_report import write_report

    verify(args.archive, args.output_dir)
    write_report(args.output_dir)
    for key in (
        "input_datasets", "contributing_students", "observations_before_merge",
        "observations_after_merge", "category_count", "image_status_counts", "tests", "data_checks",
    ):
        print(f"{key}: {summary[key]}")


if __name__ == "__main__":
    main()


