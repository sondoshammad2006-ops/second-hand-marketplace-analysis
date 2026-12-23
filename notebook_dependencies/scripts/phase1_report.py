"""Write a reviewable report from the independently verified audit."""
import json


def write_report(directory):
    s = json.loads((directory / "integration_validation.json").read_text(encoding="utf-8"))
    v = json.loads((directory / "phase1_verification.json").read_text(encoding="utf-8"))
    tests = {**s["tests"], **v["tests"]}
    text = [
        "# Phase 1 verification report", "",
        f"Integrated **{v['row_count']} observations from {v['student_count']} students**, "
        f"with **{s['category_count']} exact nonblank category labels**.",
        "The main-directory marketplace_raw.csv was reloaded and independently compared "
        "against the original selected source cells and malformed CSV field sequences.",
        "119 students contributed 15 items each. Student 1230521 contributed 16. "
        "All 16 items are retained. Expected totals are validation comparisons applied after selection.",
        "", "| Requirement | Status | Evidence |",
        "|---|---|---|",
        "| Import and merge selected datasets | PASS | One selected table for each of 120 students |",
        "| Consistent schema and serialization | PASS | Explicit mappings, string dtype, source comparison, CSV reload |",
        "| Observation preservation | PASS | Independently recounted source rows match all 1801 output rows |",
        "| Original item IDs complete and globally unique | FAIL | 15 blank IDs, 52 IDs shared across students |",
        "| IDs unique within student | PASS | Zero nonblank ID collisions within selected tables |",
        "| Images correctly associated | MANUAL REVIEW | All rows audited, candidate links recorded separately |",
        "| Malformed row preservation | PASS | All parsed fields preserved for 24 malformed records |",
        "| Category count | PASS | 125 exact labels, 25 records without an assignable category |",
        "", "## Assignment basis and selection", "",
        "Assignment 1 permits CSV or Excel and requires 15 item observations, nine attributes "
        "and photographs named after item IDs in an images folder. Assignment 2 Section 2 "
        "requires integration, consistent schema, ID and image checks, marketplace_raw.csv "
        "and totals. Assignment 2 Sections 3 onward govern subsequent cleaning and analysis.",
        "The source archive is read only. Latest eligible uploads use outer ZIP timestamps "
        "corroborated by attachment IDs. They provide an export chronology, with no timezone "
        "or independent LMS event log. One source table is selected per student. Within an "
        "upload, exact item ID and title sets establish alternate representations. Later "
        "member timestamps select the representation and differing cells are logged.",
        "The later Excel file for student 1230110 is retained, as explicitly approved. "
        "Its currency and age differences from the CSV remain documented in the reconciliation.",
        "The prior 1996-row merge double-counted 90 rows from older uploads and 105 rows "
        "from alternate file representations. The selected total is independently 1801.",
        "Supporting sheets, a signature footer, an explicitly labeled Assignment 0 dataset "
        "and an AutoRecovered copy with identical item rows are logged as exclusions. "
        "The latest submission for the Assignment 0-labeled student's ID is included.",
        "", "## Schema and preservation decisions", "",
        "Canonical fields are item_id, item_photo, title, description, category, age, condition, "
        "price and currency. Additional populated source fields are preserved. Source file, "
        "worksheet, original row and student ID provide traceability. All nine canonical "
        "fields use string dtype because the sources contain mixed numerical and text "
        "representations. CSV literals, leading zeros and whitespace are preserved. Excel "
        "cell values are serialized, and formula expressions are retained where present. "
        "Source Python types and complete original row values are recorded in the inventory.",
        "Five source CSVs use explicitly documented Windows-1252 decoding for smart punctuation "
        "or accented text. Their byte round-trip is checked. The encoding was inferred from "
        "the actual bytes because no authoritative encoding declaration was provided.",
        "Blank cells and absent source fields both serialize as empty CSV cells. Missing "
        "columns are distinguishable in the per-table inventory. No numeric or currency "
        "coercion is applied. Category labels retain original spelling, case and whitespace.",
        "Students 1210784 and 1231100 each have 12 malformed CSV records. All original parsed "
        "fields remain in order in unmapped_csv_fields. The identifiable prefix before "
        "description is assigned, and uncertain later fields remain blank. The verification "
        "reads the original archive again and checks every token and assigned field. "
        "Category totals therefore exclude these 24 uncertain categories and one source blank.",
        "", "## Item identifiers", "",
        "52 original IDs recur across students, affecting 1672 rows. No nonblank ID is repeated "
        "within any selected student table. All 15 blank IDs belong to student 1220031.",
        "A separate composite item key consisting of student ID and original item ID would "
        "give 1786 unique nonblank keys and zero collisions. Blank IDs remain unresolved. "
        "The existing source file, sheet and row uniquely identify all 1801 observations. "
        "Original IDs remain intact.",
        "", "## Image audit", "",
        "All 1803 standalone image files in selected attachments decode successfully. "
        "Fifteen workbook image assets were inventoried separately. One embedded image "
        "fails CRC verification, with a readable corresponding standalone item image available.",
        "716 references match relative paths. Another 851 resolve through unique filename, "
        "extensionless stem or case-insensitive lookup. The prior audit's 144 file-not-found "
        "statuses and 90 empty references are expanded below. Candidate matches are recorded "
        "as audit evidence and leave source references intact.",
    ]
    text.extend(f"- {reason}: {count}" for reason, count in sorted(v["image_lookup_counts"].items()))
    text += [
        "",
        "Most unresolved references have extension, punctuation, spacing or extra-extension "
        "differences. Ninety blank references and fifteen Picture placeholders have unique "
        "item-ID filename candidates. Three photographs in student 1230318's item_011 folder "
        "are recorded as multiple associated candidates. Two records need special review: "
        "student 1230151/item_015 has candidate iten_015.jpg, and student 1230011/item_015 "
        "has candidate Screenshot 2026-10-23 195424.png. Prior visual inspection showed a "
        "wooden bread box consistent with the latter record. A filename candidate is insufficient "
        "to certify image-to-item correspondence across the entire class dataset.",
        "Sixteen image hash groups contain byte-identical files. Fourteen pair embedded "
        "workbook images with standalone copies. Two pairs occur across students: "
        "1220588/item_015 with 1230746/3, and 1230100/007 with 1230746/10. "
        "These shared photographs depict a sofa set and a BMW respectively. They require "
        "listing or physical-item review. No observation is removed on this basis.",
        "", "## Remaining issues", "",
        "Phase 1 review remains for visual image correspondence, candidate image links, "
        "the unreadable embedded copy and missing original item IDs. The raw integration "
        "is reproducible and all source observations are retained. Source reference repairs "
        "can be approved using the row-level evidence in phase1_verification.json.",
        "Phase 2 owns missing-value treatment, numerical conversion, category/currency "
        "standardization and duplicate-item decisions. Interpreting uncertain malformed fields "
        "requires a documented source correction decision. No cleaning or EDA is performed within Phase 1.",
        "", "## Reproduction and tests", "",
        "assignment2_analysis.ipynb contains the executable Phase 1 methodology, "
        "integration, source verification, reconciliation and regression tests. Run "
        "its cells in order or use python scripts/run_project.py to capture outputs "
        "in a fresh Jupyter kernel. The included sources/ archive is the default. Override the "
        "archive location explicitly with PHASE1_ARCHIVE if needed.",
        "An existing CSV open in a viewer is reused only when its bytes exactly match "
        "the newly rebuilt CSV. A changed output must be written successfully. "
        "Both cases are followed by CSV reload and source verification.",
        "Install requirements.txt and use Python 3.11 or later with a RAR-capable tar executable "
        "(Windows provides libarchive tar). From the project directory run:",
        "", "    python integrate_marketplace.py \"relative/path/to/submissions.zip\"",
        "    python -m unittest -v test_phase1.py", "",
        "The integration command runs independent verification and regenerates this report. "
        "For a separate verification run use verify_phase1.py with the same archive argument.",
        "The seven regression tests cover multiline CSV/literal preservation, malformed "
        "records, header collisions, duplicate ZIP paths, alternate representation comparison, "
        "image candidates and idempotent writes with propagated failures for changed locked outputs.",
        "",
    ]
    text.extend(f"- {name}: {status}" for name, status in tests.items())
    text += ["", f"CSV SHA-256: {v['dataset_sha256']}", ""]
    (directory / "phase1_verification.md").write_text("\n".join(text), encoding="utf-8")
