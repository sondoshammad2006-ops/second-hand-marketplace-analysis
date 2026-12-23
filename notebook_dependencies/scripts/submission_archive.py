"""Read submission members directly from archives without extracting their paths."""
import io
import subprocess
import tempfile
import zipfile
from pathlib import Path, PurePosixPath


def members(source, kind=".zip", prefix="", temp_dir=None):
    """Yield (archive-relative path, bytes) for each ordinary file."""
    if kind == ".zip":
        with zipfile.ZipFile(source) as archive:
            names = [entry.filename for entry in archive.infolist() if not entry.is_dir()]
            if len(names) != len(set(names)):
                raise ValueError(f"Duplicate ZIP member paths in {prefix or source}")
            for entry in archive.infolist():
                name = entry.filename
                if entry.is_dir() or "__MACOSX" in PurePosixPath(name).parts:
                    continue
                if PurePosixPath(name).name in {".DS_Store", "Thumbs.db"}:
                    continue
                data = archive.read(entry)
                yield from member(name, data, prefix, temp_dir)
    else:
        # tar reads RAR on Windows via libarchive. Stream member bytes only.
        with tempfile.NamedTemporaryFile(suffix=".rar", dir=temp_dir, delete=False) as temp:
            temp.write(source.getvalue())
        path = Path(temp.name)
        try:
            listing = subprocess.check_output(["tar", "-tvf", str(path)]).decode("utf-8")
            names = [line.split(maxsplit=8)[-1] for line in listing.splitlines() if line.startswith("-")]
            if len(names) != len(set(names)):
                raise ValueError(f"Duplicate archive paths in {prefix}")
            for name in names:
                data = subprocess.check_output(["tar", "-xOf", str(path), "--", name])
                yield from member(name, data, prefix, temp_dir)
        finally:
            path.unlink()


def member(name, data, prefix, temp_dir):
    path = prefix + name
    suffix = PurePosixPath(name).suffix.lower()
    if suffix in {".zip", ".rar"}:
        yield from members(io.BytesIO(data), suffix, path + "!/", temp_dir)
    else:
        yield path, data


