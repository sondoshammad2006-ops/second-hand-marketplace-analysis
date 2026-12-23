"""Small, self-contained Jupyter MIME displays shared by Jupyter and the runner.

These functions format existing results only. They never change data, statistics
or figure files. The fallback runner captures the same standard MIME bundles
that IPython publishes in an interactive notebook.
"""
import base64
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from contextvars import ContextVar
from hashlib import sha256
from html import escape
import io
from pathlib import Path

import pandas as pd

_publisher = ContextVar("notebook_mime_publisher", default=None)


@contextmanager
def capture_display(publish):
    token = _publisher.set(publish)
    try:
        yield
    finally:
        _publisher.reset(token)


def _display(data, metadata=None):
    metadata = metadata or {}
    publish = _publisher.get()
    if publish is not None:
        publish(data, metadata)
    else:
        from IPython.display import display
        display(data, raw=True, metadata=metadata)


def _number(value):
    if value != 0 and abs(value) < .0001:
        return f"{value:.3g}"
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def show_table(frame, title, *, details=False, height=460, note=""):
    """Embed every row/column as escaped HTML; long tables scroll, never truncate."""
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    table = frame.copy(deep=False)
    with pd.option_context("display.max_colwidth", None):
        html = table.to_html(index=False, border=0, escape=True, na_rep="—",
                             float_format=_number, max_rows=None, max_cols=None, classes="eda-table")
    # Inline styles survive normal Jupyter/VS Code HTML sanitization. No scripts,
    # stylesheets, remote resources, or renderer-specific extensions are needed.
    html = html.replace('<table ', '<table style="border-collapse:collapse;font-size:13px;line-height:1.45;width:100%;" ')
    html = html.replace('<th>', '<th style="text-align:left;padding:8px 10px;border-bottom:2px solid #748398;white-space:normal;">')
    html = html.replace('<td>', '<td style="text-align:left;padding:7px 10px;border-bottom:1px solid #ccd3dc;vertical-align:top;overflow-wrap:anywhere;white-space:pre-wrap;max-width:30rem;">')
    label = f"{title} ({len(table):,} {'row' if len(table) == 1 else 'rows'})"
    heading = f"<p><strong>{escape(label)}</strong></p>"
    if details:
        heading = f"<summary style='cursor:pointer;padding:8px 0;'><strong>{escape(label)}</strong> — expand full table</summary>"
    limit = f"max-height:{int(height)}px;" if details or len(table) > 25 else ""
    body = (f"<div style='max-width:100%;overflow:auto;{limit}'>{html}</div>"
            + (f"<p style='font-size:12px;'>{escape(note)}</p>" if note else ""))
    content = (f"<details>{heading}{body}</details>" if details else heading + body)
    _display({"text/html": content, "text/plain": label + "\n" + table.to_string(index=False)},
             {"marketplace": {"kind": "table", "title": title, "rows": len(table),
                              "columns": list(map(str, table.columns)), "complete": True}})


def show_checks(checks, title):
    passed = sum(value == "PASS" for value in checks.values())
    show_table(pd.DataFrame(checks.items(), columns=["Check", "Status"]),
               f"{title} — {passed}/{len(checks)} PASS", details=True)


def show_figure(path, number, title, *, role="primary", note="", width=1100):
    """Embed the original PNG bytes so reopening never needs its source path."""
    payload = Path(path).read_bytes()
    if not payload.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"Expected PNG figure: {path}")
    caption = f"Figure {number:02d}. {title}"
    _display({"text/html": f"<p><strong>{escape(caption)}</strong> · {escape(role)}</p>"
              + (f"<p>{escape(note)}</p>" if note else ""), "text/plain": caption + ("\n" + note if note else "")})
    _display({"image/png": base64.b64encode(payload).decode("ascii"), "text/plain": caption},
             {"image/png": {"width": int(width)}, "marketplace": {"kind": "figure", "number": number,
              "title": title, "role": role, "sha256": sha256(payload).hexdigest()}})


def quiet_call(function, *args, **kwargs):
    """Suppress routine CLI JSON only; surface all diagnostics on an exception."""
    stream = io.StringIO()
    try:
        with redirect_stdout(stream), redirect_stderr(stream):
            return function(*args, **kwargs)
    except BaseException:
        print(stream.getvalue())
        raise
