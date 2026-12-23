"""Select one final item table per student using submission-export metadata."""
import json
import re
from collections import defaultdict
from datetime import datetime
from io import BytesIO
from zipfile import ZipFile


def attachment_path(path):
    return path.split("!/", 1)[0]


def attachment_metadata(archive):
    with ZipFile(archive) as export:
        metadata = {}
        for member in export.infolist():
            if member.is_dir():
                continue
            match = re.fullmatch(r"compressed-attachments/(\d{7})/(\d+)-.+", member.filename)
            if not match:
                raise ValueError(f"Unexpected attachment metadata path: {member.filename}")
            student, number = match.groups()
            metadata[member.filename] = {
                "student_id": student,
                "attachment_id": int(number),
                "export_timestamp": datetime(*member.date_time).isoformat(),
            }
    ordered = sorted(metadata.values(), key=lambda item: item["attachment_id"])
    ids_unique = len({item["attachment_id"] for item in ordered}) == len(ordered)
    chronological = all(
        earlier["export_timestamp"] <= later["export_timestamp"]
        for earlier, later in zip(ordered, ordered[1:])
    )
    if not ids_unique or not chronological:
        raise ValueError("Export timestamps and attachment ID order could not be reconciled")
    return metadata


def table_key(table):
    return table["source_file"], table.get("source_sheet", "")


def member_metadata(archive, attachment):
    with ZipFile(archive) as export:
        with ZipFile(BytesIO(export.read(attachment))) as uploaded:
            return {
                attachment + "!/" + entry.filename: datetime(*entry.date_time).isoformat()
                for entry in uploaded.infolist() if not entry.is_dir()
            }


def compare_representations(selected, alternate, rows, provenance):
    """Prove both files cover the same items, then log any differing cells."""
    indexes = []
    for table in (selected, alternate):
        records = rows[table_key(table)]
        indexed = {(row.get("item_id"), row.get("title")): row for row in records}
        if len(indexed) != len(records) or any(not all(key) for key in indexed):
            raise ValueError(f"Cannot align alternate representations in {table_key(table)}")
        indexes.append(indexed)
    newer, older = indexes
    if newer.keys() != older.keys():
        raise ValueError(f"Alternate representation contains unmatched items: {table_key(alternate)}")
    differences = []
    for key, row in newer.items():
        other = older[key]
        for field in sorted((row.keys() | other.keys()) - set(provenance)):
            if row.get(field) != other.get(field):
                differences.append({
                    "item_id": key[0], "title": key[1], "field": field,
                    "selected_row": row["source_row"], "selected_value": row.get(field),
                    "excluded_row": other["source_row"], "excluded_value": other.get(field),
                })
    return differences


def choose_representation(archive, attachment, tables, records, provenance):
    if len(tables) == 1:
        return tables[0], {}, []
    if not attachment.lower().endswith(".zip") or any(
        table["source_file"].count("!/") != 1 for table in tables
    ):
        raise ValueError(f"Cannot verify member timestamps for competing tables in {attachment}")
    modified = member_metadata(archive, attachment)
    # Use the later archive member date when aligned versions differ. For
    # identical contents with tied timestamps, prefer CSV to preserve text.
    ranking = sorted(
        tables,
        key=lambda table: (
            modified[table["source_file"]], table["source_file"].lower().endswith(".csv"),
        ),
        reverse=True,
    )
    selected = ranking[0]
    alternatives = []
    for alternate in ranking[1:]:
        differences = compare_representations(selected, alternate, records, provenance)
        if differences and modified[selected["source_file"]] == modified[alternate["source_file"]]:
            raise ValueError(f"Conflicting representations with tied timestamps in {attachment}")
        alternatives.append({
            "source_file": alternate["source_file"], "source_sheet": alternate["source_sheet"],
            "item_count": alternate["rows"],
            "reason": (
                "Same item IDs and titles; later ZIP member timestamp selected; field differences logged"
                if differences else "Equivalent alternate representation of the selected upload"
            ),
            "differences": differences,
        })
    return selected, modified, alternatives


def select_submissions(archive, records, inventory, prior_exclusions, provenance):
    metadata = attachment_metadata(archive)
    versions_by_student = defaultdict(dict)
    for path, evidence in metadata.items():
        versions_by_student[evidence["student_id"]][path] = {
            "attachment": path, **evidence, "tables": [],
        }

    tables_by_attachment = defaultdict(list)
    records_by_table = defaultdict(list)
    for table in inventory:
        path = attachment_path(table["source_file"])
        tables_by_attachment[path].append(table)
        versions_by_student[table["student_id"]][path]["tables"].append({
            "source_file": table["source_file"], "source_sheet": table["source_sheet"],
            "item_count": table["rows"],
        })
    for row in records:
        records_by_table[(row["source_file"], row["source_sheet"])].append(row)

    other_by_student = defaultdict(list)
    for exclusion in prior_exclusions:
        path = exclusion.get("source_file", exclusion.get("path"))
        outer = attachment_path(path)
        evidence = metadata[outer]
        student = evidence["student_id"]
        entry = {
            "source_file": path, "source_sheet": exclusion.get("source_sheet", exclusion.get("sheet", "")),
            "reason": exclusion["reason"],
        }
        if "rows" in exclusion:
            entry["item_count"] = exclusion["rows"]
        other_by_student[student].append(entry)
        versions_by_student[student][outer]["tables"].append({**entry, "eligible": False})

    selected_tables, reconciliation, allowed_images = [], [], {}
    for student, versions in sorted(versions_by_student.items()):
        uploads = sorted(versions.values(), key=lambda item: (
            item["export_timestamp"], item["attachment_id"]
        ), reverse=True)
        eligible = [version for version in uploads if tables_by_attachment[version["attachment"]]]
        if not eligible:
            raise ValueError(f"No valid Assignment 1 table in attachments for {student}")
        final = eligible[0]
        path = final["attachment"]
        table, modified, alternates = choose_representation(
            archive, path, tables_by_attachment[path], records_by_table, provenance
        )
        selected_tables.append(table)
        exclusions = list(other_by_student[student]) + alternates
        for older in eligible[1:]:
            for candidate in older["tables"]:
                if candidate.get("eligible") is not False:
                    exclusions.append({**candidate, "reason": "Superseded upload in export chronology"})
        for candidate in final["tables"]:
            if candidate["source_file"] in modified:
                candidate["member_timestamp"] = modified[candidate["source_file"]]

        selected_rows = records_by_table[table_key(table)]
        if len(selected_rows) != table["rows"]:
            raise ValueError(f"Selected row count disagrees with source inventory for {student}")
        # The split CSV/images submission has two outer members sharing the
        # exact export timestamp. Include its image sidecar in that upload.
        sidecars = [
            v["attachment"] for v in uploads
            if v["attachment"] != path and v["export_timestamp"] == final["export_timestamp"]
            and not v["tables"]
        ]
        allowed_images[student] = {path, *sidecars}
        evidence = (
            "Latest eligible outer ZIP entry timestamp, corroborated by attachment ID"
            if len(eligible) > 1 else "Only eligible upload in the submission export"
        )
        if alternates:
            evidence += "; matched alternate items by exact ID and title"
            if any(a["differences"] for a in alternates):
                evidence += "; selected later inner ZIP timestamp"
            else:
                evidence += "; preferred later member timestamp, CSV on an exact tie"
        reconciliation.append({
            "student_id": student,
            "available_submission_versions": uploads,
            "selected_version": {
                "attachment": path,
                "attachment_id": final["attachment_id"],
                "export_timestamp": final["export_timestamp"],
            },
            "selection_evidence": evidence,
            "included_source_files": [{
                "source_file": table["source_file"], "source_sheet": table["source_sheet"],
                "member_timestamp": modified.get(table["source_file"]),
                "sha256": table["source_file_sha256"],
            }],
            "included_image_sidecars": sidecars,
            "final_item_count": len(selected_rows),
            "excluded_files": exclusions,
        })
    selected_keys = {table_key(table) for table in selected_tables}
    filtered = [
        row for row in records if (row["source_file"], row["source_sheet"]) in selected_keys
    ]
    return filtered, selected_tables, reconciliation, allowed_images, len(metadata)


def reconciliation_csv(reconciliation):
    """Flatten the table while keeping version and exclusion details structured."""
    return [
        {
            key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
            for key, value in entry.items()
        }
        for entry in reconciliation
    ]

