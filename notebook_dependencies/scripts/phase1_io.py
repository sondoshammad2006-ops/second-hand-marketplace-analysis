"""Idempotent, atomic output writes for files that may be open in desktop viewers."""
from pathlib import Path
import tempfile


def write_bytes_if_changed(path, data):
    """Leave identical outputs alone and publish changed bytes without truncating the original."""
    path = Path(path)
    if path.exists() and path.read_bytes() == data:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + "-", suffix=".tmp", delete=False) as handle:
        staged = Path(handle.name)
        handle.write(data)
    try:
        staged.replace(path)
    finally:
        if staged.exists():
            staged.unlink()


def write_text_if_changed(path, text):
    write_bytes_if_changed(path, text.encode("utf-8"))


def project_path(directory, name):
    """Resolve submission deliverables beside the dependencies directory.

    Scratch projects used by the existing tests retain their local layout.
    All other paths remain relative to the supplied working directory.
    """
    directory = Path(directory)
    deliverables = {
        "marketplace_raw.csv", "marketplace_cleaned.csv",
        "assignment2_analysis.ipynb", "assignment2_report.pdf",
    }
    if directory.name == "notebook_dependencies" and name in deliverables:
        return directory.parent / name
    return directory / name
