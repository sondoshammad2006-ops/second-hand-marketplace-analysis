"""Phase 3 EDA using finalized reported observations; no cleaning or deletion."""
import argparse
import hashlib
import importlib.util
import json
from io import BytesIO
import os
import platform
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from phase1_io import project_path

FEATURES = ["age", "condition", "price"]
RELEVANT_COLUMNS = ["item_id", "item_photo", "title", "description", "category",
                    "age", "condition", "price", "currency"]


def missing_summary(frame):
    """Count actual blanks/nulls, not review flags or unresolved image lookups."""
    rows = []
    for field in RELEVANT_COLUMNS:
        if field in frame:
            missing = frame[field].isna() | frame[field].astype("string").str.strip().eq("").fillna(False)
            rows.append({"column": field, "missing_count": int(missing.sum()),
                         "percent_all_records": 100 * missing.sum() / len(frame), "records": len(frame)})
    return pd.DataFrame(rows)


def focused_values(series):
    """Display-only upper 95th percentile window, including boundary ties."""
    values = series.dropna().astype(float)
    upper = float(values.quantile(.95))
    return values[values <= upper], upper, int((values > upper).sum())


def protect(project, output):
    manifest = json.loads((output / "protected_inputs.json").read_text(encoding="utf-8"))
    changed = [name for name, digest in manifest.items()
               if not (project / name).is_file()
               or hashlib.sha256((project / name).read_bytes()).hexdigest() != digest]
    if changed:
        raise RuntimeError(f"Protected Phase 1/2 files changed: {changed}")
    return manifest


def load_data(project):
    path = project_path(project, "marketplace_cleaned.csv")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    audit = json.loads((project / "phase2_quality.json").read_text(encoding="utf-8"))
    if digest != audit["cleaned_sha256"]:
        raise ValueError("Cleaned CSV differs from finalized Phase 2 fingerprint")
    frame = pd.read_csv(path, dtype="string", keep_default_na=False, na_filter=False)
    if not set(RELEVANT_COLUMNS).issubset(frame.columns) or {"link", "extra_unnamed_11"}.intersection(frame.columns):
        raise ValueError("Cleaned analytical schema differs from the approved nine attributes plus audit metadata")
    if frame.record_id.duplicated().any():
        raise ValueError("Duplicate observation keys")
    for field in FEATURES:
        frame[field] = pd.array([None if v == "" else float(v) for v in frame[field]],
                                dtype="Int64" if field == "condition" else "Float64")
        if not frame[field].dropna().map(np.isfinite).all():
            raise ValueError(f"Nonfinite {field}")
    return frame, audit, digest


def frequencies(frame, field, levels=None):
    values = frame[field].astype("string").fillna("Missing").replace("", "Missing")
    counts = values.value_counts()
    counts = counts.reindex(levels, fill_value=0) if levels else counts.sort_values(ascending=False, kind="stable")
    return pd.DataFrame({field: counts.index, "count": counts.values,
                         "percent_all_records": 100 * counts.values / len(frame)})


def descriptive(series):
    values = series.dropna().astype(float)
    return {"n": len(values), "mean": values.mean(), "median": values.median(),
            "minimum": values.min(), "maximum": values.max(), "sample_std": values.std(ddof=1),
            "q1": values.quantile(.25), "q3": values.quantile(.75)}


def price_table(frame, groups):
    rows = []
    for key, group in frame[frame.currency != ""].groupby(groups, dropna=False, observed=True, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rows.append(dict(zip(groups, key)) | {
            "records": len(group), "missing_price": int(group.price.isna().sum()),
            **descriptive(group.price),
        })
    return pd.DataFrame(rows)


def paired_correlation(x, y, method="spearman"):
    paired = pd.DataFrame({"x": x, "y": y}).dropna().astype(float)
    n = len(paired)
    if n < 3 or paired.x.nunique() < 2 or paired.y.nunique() < 2:
        return n, np.nan
    if method == "spearman":
        paired = paired.rank(method="average")
    return n, float(paired.x.corr(paired.y, method="pearson"))


def prepare_tables(frame):
    tables = {
        "missing_values_summary": missing_summary(frame),
        "price_descriptive_by_currency": price_table(frame, ["currency"]),
        "reported_age_descriptive": pd.DataFrame([{
            "records": len(frame), "missing_age": int(frame.age.isna().sum()), **descriptive(frame.age),
        }]),
        "condition_frequency": frequencies(frame, "condition", ["1", "2", "3", "4", "5", "Missing"]),
        "category_frequency": frequencies(frame, "category"),
        "price_by_condition_currency": price_table(frame, ["currency", "condition"]),
        "price_by_category_currency": price_table(frame, ["currency", "category"]),
        "price_by_category_condition_currency": price_table(frame, ["currency", "category", "condition"]),
    }
    correlations = []
    for currency, group in frame[frame.currency != ""].groupby("currency", sort=True):
        for i, first in enumerate(FEATURES):
            for second in FEATURES[i:]:
                for method in ("spearman", "pearson"):
                    n, coefficient = paired_correlation(group[first], group[second], method)
                    correlations.append({"currency": currency, "first": first, "second": second,
                                         "method": method, "pairwise_n": n, "coefficient": coefficient})
    tables["correlations_by_currency"] = pd.DataFrame(correlations)
    counts = pd.crosstab(frame.category, frame.condition.astype("string").fillna("Missing")).reindex(
        columns=["1", "2", "3", "4", "5", "Missing"], fill_value=0
    )
    tables["condition_by_category_counts"] = counts.reset_index()
    tables["condition_by_category_percent"] = (counts.div(counts.sum(axis=1), axis=0) * 100).reset_index()
    enriched = frame.copy()
    enriched["reported_age_band"] = pd.cut(
        enriched.age.astype(float), bins=[0, 1, 3, 5, 10, np.inf], right=False,
        labels=["[0,1)", "[1,3)", "[3,5)", "[5,10)", "[10,infinity)"],
    ).astype("string").fillna("Missing age")
    tables["price_by_age_band_condition_category_currency"] = price_table(
        enriched, ["currency", "category", "reported_age_band", "condition"]
    )
    conditional = []
    for key, group in frame[frame.currency != ""].groupby(
        ["currency", "category", "condition"], dropna=False, sort=True
    ):
        n, coefficient = paired_correlation(group.age, group.price)
        conditional.append(dict(zip(["currency", "category", "condition"], key))
                           | {"age_price_pair_n": n, "age_price_spearman": coefficient})
    tables["age_price_by_condition_category_currency"] = pd.DataFrame(conditional)
    availability = frame[["record_id", "source_student_id", "source_file", "source_row", "category",
                          "currency", "currency_resolution", "age_context_status", "quality_flags"]].copy()
    availability["has_price"] = frame.price.notna()
    availability["has_reported_age"] = frame.age.notna()
    availability["has_condition"] = frame.condition.notna()
    availability["identified_currency"] = frame.currency != ""
    availability["price_summary_eligible"] = frame.price.notna() & (frame.currency != "")
    availability["age_price_pair_eligible"] = availability.price_summary_eligible & frame.age.notna()
    availability["condition_price_pair_eligible"] = availability.price_summary_eligible & frame.condition.notna()
    tables["record_availability"] = availability
    usd = frame[frame.currency == "USD"]
    tables["usd_currency_convention_sensitivity"] = pd.DataFrame([
        {"scope": "All USD-coded observations; primary analysis", "records": len(usd), **descriptive(usd.price)},
        {"scope": "Source-code USD only; sensitivity, primary sample unchanged",
         "records": int((usd.currency_resolution != "project_convention_USD").sum()),
         **descriptive(usd.loc[usd.currency_resolution != "project_convention_USD", "price"])},
    ])
    return tables


def plotting(output):
    if importlib.util.find_spec("matplotlib") is None:
        if os.environ.get("PHASE3_DEPENDENCIES"):
            sys.path.append(os.environ["PHASE3_DEPENDENCIES"])
        if importlib.util.find_spec("matplotlib") is None:
            raise ImportError("Install requirements.txt or set PHASE3_DEPENDENCIES")
    os.environ.setdefault("MPLCONFIGDIR", str((output / ".matplotlib").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
                         "axes.labelsize": 9, "savefig.dpi": 160,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt, matplotlib


def age_distribution_figure(frame, plt):
    """Full linear histogram plus an unbinned exact-count view of the upper tail."""
    values = frame.age.dropna().astype(float)
    cutoff = float(values.quantile(.95))
    tail = values[values > cutoff].value_counts().sort_index()
    fig, (overview, detail) = plt.subplots(2, 1, figsize=(12, 9))
    overview.hist(values, bins=40, color="#267a8d", edgecolor="white")
    overview.axvline(values.mean(), color="#b04a25", linestyle="--", label=f"Mean {values.mean():.2f} years")
    overview.axvline(values.median(), color="#263c66", label=f"Median {values.median():.2f} years")
    overview.axvspan(cutoff, values.max(), color="#b56a35", alpha=.08,
                    label=f"Tail detail below: age > {cutoff:g} years")
    overview.legend(loc="upper right", fontsize=9)
    overview.set(xlabel="Reported age (years; linear scale)", ylabel="Observations per equal-width bin",
                 title="A. Full observed range — all available ages; 40 equal-width bins")
    detail.vlines(tail.index, 0, tail.values, color="#b56a35", linewidth=1)
    detail.scatter(tail.index, tail.values, color="#b56a35", s=24, zorder=3)
    detail.set(xlabel="Reported age (years; linear scale)", ylabel="Observations at the exact reported age",
               title=f"B. Upper-tail detail — {len(values[values > cutoff])} observations above P95 ({cutoff:g} years)",
               xlim=(cutoff - 1, values.max() + 6), ylim=(0, tail.max() + 1.3))
    detail.set_yticks(range(int(tail.max()) + 1))
    detail.grid(axis="y", alpha=.2)
    oldest = float(values.max())
    detail.annotate(f"Oldest reported age: {oldest:g} years\nn={int(tail.loc[oldest])}",
                    xy=(oldest, tail.loc[oldest]), xytext=(-10, 55), textcoords="offset points",
                    ha="right", arrowprops={"arrowstyle": "->", "color": "#555555"})
    fig.suptitle(f"Reported age distribution — observed n={len(values):,}; missing={frame.age.isna().sum():,}", fontsize=14)
    fig.text(.06, .02, "Tail cutoff is a display choice, not an outlier rule. Each lower-panel dot gives an exact-age count; all values remain unchanged.", fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, .95), h_pad=2.5)
    return fig


def age_price_points(ax, group):
    """Plot every available pair at its exact source-derived coordinates, without jitter."""
    return ax.scatter(group.age, group.price, s=27, alpha=.65, color="#126782",
                      edgecolors="white", linewidths=.3)


def make_figures(frame, tables, output):
    plt, matplotlib = plotting(output)
    folder = output / "figures"
    folder.mkdir(exist_ok=True)
    artifacts = []

    def save(fig, name):
        buffer = BytesIO()
        fig.savefig(buffer, format="png", bbox_inches="tight", metadata={"Software": "ENCS5341 Phase 3"})
        payload = buffer.getvalue()
        target = folder / name
        # Publish a complete file atomically; direct truncation can fail for
        # cloud-backed files currently shown in a desktop image preview.
        if not target.exists() or target.read_bytes() != payload:
            with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".png", delete=False) as handle:
                staged = Path(handle.name)
                handle.write(payload)
            try:
                staged.replace(target)
            finally:
                if staged.exists():
                    staged.unlink()
        plt.close(fig)
        artifacts.append("figures/" + name)

    counts = tables["category_frequency"]
    for name, selected in [("01_category_top15.png", counts.head(15)), ("02_category_all.png", counts)]:
        if name == "02_category_all.png":
            fig, axes = plt.subplots(1, 3, figsize=(24, 10))
            page_size = (len(selected) + 2) // 3
            for index, ax in enumerate(axes):
                page = selected.iloc[index * page_size:(index + 1) * page_size].iloc[::-1]
                ax.barh(page.category, page["count"], color="#267a8d")
                ax.set(xlabel="Observations", title=f"Frequency ranks {index * page_size + 1}–{index * page_size + len(page)}")
                ax.tick_params(axis="y", labelsize=8)
                ax.set_xlim(0, selected["count"].max() * 1.14)
                for i, value in enumerate(page["count"]):
                    ax.text(value + 1, i, str(value), va="center", fontsize=8)
            fig.suptitle("All final categories — common count scale across panels")
            fig.tight_layout(rect=(0, 0, 1, .96))
            save(fig, name)
            continue
        fig, ax = plt.subplots(figsize=(12, 6))
        selected = selected.iloc[::-1]
        ax.barh(selected.category, selected["count"], color="#267a8d")
        ax.set(xlabel="Source observations", title="Most frequent categories — top 15"
               if len(selected) == 15 else "All final categories")
        for i, value in enumerate(selected["count"]):
            ax.text(value + 1, i, str(value), va="center", fontsize=8)
        ax.set_xlim(0, selected["count"].max() * 1.13)
        fig.tight_layout()
        save(fig, name)
    fig = age_distribution_figure(frame, plt)
    save(fig, "03_reported_age_distribution.png")
    fig, ax = plt.subplots(figsize=(9, 5))
    condition = tables["condition_frequency"]
    ax.bar(condition.condition, condition["count"], color=["#617e91"] * 5 + ["#aaaaaa"])
    ax.set(xlabel="Reported condition score (1–5)", ylabel="Observations", title="Condition counts, including missing")
    for i, value in enumerate(condition["count"]):
        ax.text(i, value + 6, str(value), ha="center")
    fig.tight_layout()
    save(fig, "04_condition_frequency.png")
    currencies = tables["price_descriptive_by_currency"].sort_values(["n", "currency"], ascending=[False, True])
    shown = list(currencies.loc[currencies.n >= 20, "currency"])
    panel_rows = max(1, (len(shown) + 1) // 2)

    def panels(title):
        fig, axes = plt.subplots(panel_rows, 2, figsize=(14, 4.4 * panel_rows), squeeze=False)
        for ax in list(axes.flat)[len(shown):]:
            ax.set_visible(False)
        fig.suptitle(title, fontsize=13)
        return fig, list(axes.flat)

    for transformed, name in [(False, "05_price_distributions_linear.png"), (True, "06_price_distributions_log1p.png")]:
        fig, axes = panels("Reported prices by currency — currencies with at least 20 prices")
        for ax, code in zip(axes, shown):
            values = frame.loc[frame.currency == code, "price"].dropna().astype(float)
            ax.hist(np.log1p(values) if transformed else values, bins=35, color="#267a8d", edgecolor="white")
            transform = np.log1p if transformed else float
            ax.axvline(transform(values.mean()), color="#b04a25", linestyle="--", label=f"Mean {values.mean():,.1f}")
            ax.axvline(transform(values.median()), color="#263c66", label=f"Median {values.median():,.1f}")
            ax.legend(fontsize=8)
            ax.set(xlabel=f"log(1 + price in {code})" if transformed else f"Price ({code})",
                   ylabel="Observations", title=f"{code}: n={len(values)}")
        fig.tight_layout(rect=(0, 0, 1, .95))
        save(fig, name)

    fig, axes = panels("Condition and reported price — full observed ranges")
    for ax, code in zip(axes, shown):
        group = frame[frame.currency == code]
        values = [group.loc[group.condition == score, "price"].dropna().astype(float) for score in range(1, 6)]
        ax.boxplot(values, tick_labels=[f"{s}\nn={len(v)}" for s, v in zip(range(1, 6), values)], showfliers=True)
        ax.set_yscale("symlog", linthresh=1)
        ax.set(xlabel="Condition score", ylabel=f"Price ({code}; symmetric log)", title=code)
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, "07_condition_price.png")
    fig, axes = panels("Reported age and price — all available pairs")
    for ax, code in zip(axes, shown):
        group = frame.loc[frame.currency == code].dropna(subset=["age", "price"])
        age_price_points(ax, group)
        ax.set_yscale("symlog", linthresh=1)
        ax.set(xlabel="Reported age (years)", ylabel=f"Price ({code}; symmetric log)",
               title=f"{code}: paired n={len(group)}")
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, "08_age_price.png")
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    fig.suptitle("Category and price — 10 largest priced groups in ILS and USD", fontsize=13)
    for ax, code in zip(axes, ["ILS", "USD"]):
        group = frame[(frame.currency == code) & frame.price.notna()]
        top = list(group.category.value_counts().head(10).index)
        values = [group.loc[group.category == cat, "price"].astype(float) for cat in top]
        ax.boxplot(values, orientation="horizontal",
                   tick_labels=[f"{cat} (n={len(v)})" for cat, v in zip(top, values)], showfliers=True)
        ax.set_xscale("symlog", linthresh=1)
        ax.set(xlabel=f"Price ({code}; symmetric log)", title=code)
        ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, "09_category_price.png")
    percentages = tables["condition_by_category_percent"].set_index("category")
    all_counts = tables["condition_by_category_counts"].set_index("category").sum(axis=1)
    order = list(counts.category)
    fig, axes = plt.subplots(1, 3, figsize=(24, 11))
    page_size = (len(order) + 2) // 3
    for index, ax in enumerate(axes):
        page = order[index * page_size:(index + 1) * page_size]
        im = ax.imshow(percentages.loc[page].astype(float), aspect="auto", vmin=0, vmax=100, cmap="Blues")
        ax.set_yticks(range(len(page)), [f"{cat} (n={all_counts[cat]})" for cat in page])
        ax.set_xticks(range(6), ["1", "2", "3", "4", "5", "Missing"])
        ax.set(xlabel="Condition", title=f"Category frequency ranks {index * page_size + 1}–{index * page_size + len(page)}")
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("Supplementary: within-category condition percentages (missing included)\nSparse rows can appear extreme; inspect category n", fontsize=13)
    fig.tight_layout(rect=(0, 0, .95, .96))
    cax = fig.add_axes([.96, .20, .008, .60])
    fig.colorbar(im, cax=cax, label="Within-category percentage")
    save(fig, "10_category_condition.png")
    fig, axes = panels("Spearman rank correlations — pairwise available observations")
    correlations = tables["correlations_by_currency"]
    for ax, code in zip(axes, shown):
        matrix = np.full((3, 3), np.nan)
        for a, first in enumerate(FEATURES):
            for b in range(a, 3):
                second = FEATURES[b]
                entry = correlations[(correlations.currency == code) & (correlations.method == "spearman")
                                     & (correlations["first"] == first) & (correlations["second"] == second)].iloc[0]
                matrix[a, b] = matrix[b, a] = entry.coefficient
        im = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
        for a in range(3):
            for b in range(3):
                entry = correlations[(correlations.currency == code) & (correlations.method == "spearman")
                                     & (correlations["first"] == FEATURES[min(a, b)])
                                     & (correlations["second"] == FEATURES[max(a, b)])].iloc[0]
                label = ("NA" if pd.isna(entry.coefficient) else f"{entry.coefficient:.2f}") + f"\nn={entry.pairwise_n}"
                color = "white" if pd.notna(entry.coefficient) and abs(entry.coefficient) > .55 else "black"
                ax.text(b, a, label, ha="center", va="center", fontsize=8, color=color)
        ax.set_xticks(range(3), ["Reported age", "Condition", "Price"])
        ax.set_yticks(range(3), ["Reported age", "Condition", "Price"])
        ax.set_title(code)
    fig.subplots_adjust(top=.88, hspace=.45, wspace=.45, right=.82)
    color_axis = fig.add_axes([.88, .20, .018, .60])
    fig.colorbar(im, cax=color_axis, label="Spearman rho")
    save(fig, "11_rank_correlations.png")
    primary = shown[0]
    primary_group = frame[(frame.currency == primary) & frame.price.notna()]
    categories = list(primary_group.category.value_counts().head(6).index)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), squeeze=False)
    for ax, cat in zip(axes.flat, categories):
        group = primary_group[primary_group.category == cat]
        values = [group.loc[group.condition == score, "price"].astype(float) for score in range(1, 6)]
        ax.boxplot(values, tick_labels=[f"{s}\nn={len(v)}" for s, v in zip(range(1, 6), values)], showfliers=True)
        ax.set_yscale("symlog", linthresh=1)
        ax.set(title=cat, xlabel="Condition score", ylabel=f"Price ({primary}; symmetric log)")
    fig.suptitle(f"Condition–price comparisons within categories — {primary}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, "12_category_condition_price.png")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), squeeze=False)
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6F4E7C"]
    markers = ["v", "s", "D", "o", "^"]
    for ax, cat in zip(axes.flat, categories):
        group = primary_group[primary_group.category == cat].dropna(subset=["age"])
        for score, color, marker in zip(range(1, 6), colors, markers):
            known = group[group.condition == score]
            ax.scatter(known.age, known.price, color=color, marker=marker, s=38,
                       alpha=.75, edgecolors="white", linewidths=.35)
        missing = group[group.condition.isna()]
        ax.scatter(missing.age, missing.price, color="#555555", marker="x", s=38, linewidths=1.2)
        ax.set_yscale("symlog", linthresh=1)
        ax.set(title=f"{cat}: paired n={len(group)}", xlabel="Reported age (years)",
               ylabel=f"Price ({primary}; symmetric log)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=m, color=c, linestyle="none", markersize=7, label=label)
               for c, m, label in zip(colors, markers, ["1 Very poor", "2 Poor", "3 Fair", "4 Good", "5 Like new"])]
    handles.append(Line2D([], [], marker="x", color="#555555", linestyle="none", label="Missing condition"))
    fig.suptitle(f"Reported age, condition and price by category — {primary}", fontsize=13)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .95), ncol=6, frameon=False)
    fig.subplots_adjust(top=.83, bottom=.10, hspace=.50, wspace=.35)
    fig.text(.05, .025, "Every available pair is plotted at its exact coordinates; repeated points may overlap. No jitter or record removal.", fontsize=9)
    save(fig, "13_category_age_condition_price.png")
    # Companion views never replace full-range figures or alter analysis samples.
    missing = tables["missing_values_summary"].sort_values("missing_count", kind="stable")
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.barh(missing.column, missing.percent_all_records, color="#b56a35")
    for i, row in enumerate(missing.itertuples()):
        ax.text(row.percent_all_records + .6, i, f"{row.missing_count:,} ({row.percent_all_records:.2f}%)", va="center")
    ax.set(xlim=(0, max(5, missing.percent_all_records.max() * 1.38)), xlabel=f"Missing values (% of all {len(frame):,} observations)",
           title="Missing Values Summary — finalized analytical fields")
    fig.text(.02, .01, "Blanks/nulls only. A present image reference is not proof of a resolved image. Currency blanks mean unidentified currency.", fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, 1))
    save(fig, "14_missing_values_summary.png")

    values, upper, outside = focused_values(frame.age)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.hist(values, bins=30, color="#267a8d", edgecolor="white")
    ax.set(xlabel="Reported age (years)", ylabel="Observations",
           title=f"Reported age — focused view ≤95th percentile ({upper:.2f} years)")
    ax.text(.98, .95, f"Shown n={len(values)}; {outside} above window\nMissing={frame.age.isna().sum()}; full range in Figure 03",
            transform=ax.transAxes, ha="right", va="top")
    fig.tight_layout()
    save(fig, "15_reported_age_focused.png")

    windows = []
    fig, axes = panels("Prices — focused linear views (full ranges in Figures 05–06)")
    for ax, code in zip(axes, shown):
        values, upper, outside = focused_values(frame.loc[frame.currency == code, "price"])
        windows.append({"variable": "price", "currency": code, "upper_95th_percentile": upper,
                        "shown_n": len(values), "above_window": outside})
        ax.hist(values, bins=30, color="#267a8d", edgecolor="white")
        ax.set(xlabel=f"Price ({code})", ylabel="Observations",
               title=f"{code}: ≤P95 {upper:,.2f}; shown {len(values)}, above {outside}")
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, "16_price_focused.png")

    fig, axes = panels("Age and price — focused age windows; unrestricted price axes")
    for ax, code in zip(axes, shown):
        group = frame.loc[frame.currency == code].dropna(subset=["age", "price"])
        _, upper, outside = focused_values(group.age)
        visible = group[group.age <= upper]
        age_price_points(ax, visible)
        ax.set_yscale("symlog", linthresh=1)
        ax.set(xlabel="Reported age (years)", ylabel=f"Price ({code}; symmetric log)",
               title=f"{code}: age ≤P95 {upper:.2f}; shown {len(visible)}, above {outside}")
        windows.append({"variable": "age_price_pair_age", "currency": code,
                        "upper_95th_percentile": upper, "shown_n": len(visible), "above_window": outside})
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, "17_age_price_focused.png")

    fig, ax = plt.subplots(figsize=(11, 6))
    values = [frame.loc[frame.condition == score, "age"].dropna().astype(float) for score in range(1, 6)]
    ax.boxplot(values, tick_labels=[f"{s}\nn={len(v)}" for s, v in zip(range(1, 6), values)], showfliers=True)
    ax.set_yscale("symlog", linthresh=1)
    ax.set(xlabel="Reported condition score", ylabel="Reported age (years; symmetric log)",
           title="Reported age by condition — full available age range")
    fig.tight_layout()
    save(fig, "18_age_condition.png")

    fig, ax = plt.subplots(figsize=(11, 7))
    currency = frequencies(frame, "currency").iloc[::-1]
    ax.barh(currency.currency, currency["count"], color="#617e91")
    for i, row in enumerate(currency.itertuples()):
        ax.text(row.count + 8, i, f"{row.count} ({row.percent_all_records:.1f}%)", va="center", fontsize=8)
    ax.set(xlim=(0, currency["count"].max() * 1.22), xlabel="Observations",
           title="Currency coverage — all records (Missing = unidentified currency)")
    fig.tight_layout()
    save(fig, "19_currency_coverage.png")

    fig, ax = plt.subplots(figsize=(12, 7))
    top = order[:15][::-1]
    left = np.zeros(len(top))
    colors = ["#440154", "#3b528b", "#21918c", "#5ec962", "#c5df36", "#b0b0b0"]
    for col, color in zip(percentages.columns, colors):
        widths = percentages.loc[top, col].astype(float).to_numpy()
        ax.barh([f"{cat} (n={all_counts[cat]})" for cat in top], widths, left=left, color=color, label=col)
        left += widths
    ax.set(xlim=(0, 100), xlabel="Percentage of all category observations",
           title="Condition composition — 15 most frequent categories")
    ax.legend(title="Condition", ncol=6, loc="upper center", bbox_to_anchor=(.5, -.12))
    fig.tight_layout(rect=(0, .08, 1, 1))
    save(fig, "20_category_condition_overview.png")
    age_values, upper, outside = focused_values(frame.age)
    windows.append({"variable": "age", "currency": "all", "upper_95th_percentile": upper,
                    "shown_n": len(age_values), "above_window": outside})
    tables["visualization_windows"] = pd.DataFrame(windows)
    return artifacts, shown, primary, matplotlib.__version__


def validate(frame, tables, audit, project, output):
    prices = tables["price_descriptive_by_currency"]
    availability = tables["record_availability"]
    eligible = int((frame.price.notna() & (frame.currency != "")).sum())
    checks = {
        "missing_summary_denominator": (tables["missing_values_summary"].records == len(frame)).all(),
        "missing_summary_percentages": np.allclose(tables["missing_values_summary"].percent_all_records,
            100 * tables["missing_values_summary"].missing_count / len(frame)),
        "focused_windows_account_for_all_available_values": all(
            row.shown_n + row.above_window == int((
                frame.age.notna() if row.variable == "age" else
                ((frame.currency == row.currency) & frame.price.notna() & frame.age.notna())
                if row.variable == "age_price_pair_age" else
                ((frame.currency == row.currency) & frame.price.notna())
            ).sum()) for row in tables["visualization_windows"].itertuples()),
        "all_source_records_retained": len(frame) == audit["rows_after"],
        "unique_observation_ids": frame.record_id.is_unique,
        "availability_covers_every_record": set(availability.record_id) == set(frame.record_id) and len(availability) == len(frame),
        "category_counts_cover_all_records": int(tables["category_frequency"]["count"].sum()) == len(frame),
        "condition_counts_include_missing": int(tables["condition_frequency"]["count"].sum()) == len(frame),
        "age_available_plus_missing": int(tables["reported_age_descriptive"].iloc[0]["n"] + frame.age.isna().sum()) == len(frame),
        "price_summary_coverage": int(prices.n.sum()) == eligible,
        "currency_units_kept_separate": set(prices.currency) == set(frame.loc[frame.currency != "", "currency"]),
        "sample_SD_ddof1": all(
            (pd.isna(row.sample_std) and row.n < 2) or np.isclose(row.sample_std,
                frame.loc[frame.currency == row.currency, "price"].dropna().astype(float).std(ddof=1))
            for row in prices.itertuples()
        ),
        "category_condition_counts_complete": int(tables["condition_by_category_counts"].iloc[:, 1:].to_numpy().sum()) == len(frame),
        "category_condition_percent_denominators": np.allclose(tables["condition_by_category_percent"].iloc[:, 1:].sum(axis=1), 100),
        "multivariate_counts_cover_all_eligible_prices": int(tables["price_by_category_condition_currency"].n.sum()) == eligible,
        "age_bands_keep_missing_age_condition": int(tables["price_by_age_band_condition_category_currency"].n.sum()) == eligible,
        "zero_prices_retained": int((frame.price == 0).sum()) == len(audit["zero_price_investigations"]),
        "held_duplicate_records_retained": all(
            r["record_id"] in set(frame.record_id) for g in audit["suspected_duplicate_groups_on_hold"] for r in g["records"]),
        "flagged_source_ages_retained": frame.loc[frame.age_context_status == "strong_model_date_contradiction", "age"].notna().all(),
        "USD_convention_in_primary_sample": int(tables["usd_currency_convention_sensitivity"].iloc[0]["records"]) == int((frame.currency == "USD").sum()),
        "immutable_source_integration_evidence_unchanged": bool(protect(project, output)),
        "correlation_bounds": tables["correlations_by_currency"].coefficient.dropna().between(-1.0000000001, 1.0000000001).all(),
        "insufficient_pair_correlations_undefined": tables["correlations_by_currency"].loc[
            tables["correlations_by_currency"].pairwise_n < 3, "coefficient"].isna().all(),
        "correlation_pair_counts_exact": all(
            row.pairwise_n == int((
                (frame.currency == row.currency) & frame[row.first].notna() & frame[row.second].notna()
            ).sum()) for row in tables["correlations_by_currency"].itertuples()
        ),
    }
    return {name: "PASS" if bool(value) else "FAIL" for name, value in checks.items()}


def write_report(summary, tables, output):
    age = tables["reported_age_descriptive"].iloc[0]
    top = tables["category_frequency"].iloc[0]
    mode = tables["condition_frequency"].query("condition != 'Missing'").sort_values("count", ascending=False).iloc[0]
    lines = [
        "# Phase 3 exploratory data analysis", "",
        "Assignment 2 Section 4 only. This document records EDA methods, descriptive results and limitations. "
        "Section 5 Insight Discovery is outside this phase.", "",
        f"All {summary['records']} observations from {summary['students']} students are retained, including "
        f"{summary['held_duplicate_records']} records in the six held duplicate groups.",
        "The protected_inputs.json manifest fingerprints immutable Phase 1 artifacts and retained evidence. "
        "The final schema revision excludes only source-only captions/signature columns; raw data and all "
        "non-category cleaned values are independently checked against the validated pre-consolidation baseline. "
        f"The {summary['category_changes']} approved category changes produce {summary['category_count']} final groups; original_category and "
        "previous_cleaned_category preserve both earlier stages.", "",
        "## Methods and denominators", "",
        "- The statistical unit is a submitted observation, not an authenticated unique physical item.",
        "- Prices are summarized separately by stated currency. No pooled monetary mean, exchange rate or imputation is used. "
        "Unknown-currency prices remain in the coverage ledger but have no meaningful pooled price summary.",
        "- Primary USD results retain the approved dollar convention. A clearly labeled source-code USD sensitivity table "
        "shows its influence while preserving all records in the primary analyses.",
        "- Calculations use available values with explicit n. Missing condition is retained in frequency/composition tables. "
        "Conditional tables retain missing-age bands and missing-condition groups.",
        "- Condition is ordinal. Spearman correlations use average ranks for ties after selecting available pairs. "
        "Pearson coefficients are supplemental diagnostics. No p-values or independent-sampling confidence intervals "
        "are claimed for this convenience sample.",
        "- All numerical values and outliers remain. Age summaries describe reported estimates, including flagged "
        "contradictions. No new special treatment or source correction is applied.",
        "- Sample standard deviation uses ddof=1 and is undefined at n<2. Correlations are undefined at fewer than "
        "three pairs or when a variable is constant.",
        "- Full-range linear and log1p histograms are provided. Symmetric-log price axes retain the legitimate zero "
        "and extreme values. Every axis identifies its currency and transformation.",
        "- Currency figures require at least 20 observed prices. Category price plots show ten largest priced groups "
        "in ILS and USD. Detailed multivariate figures use the most represented priced currency and its six largest "
        "priced categories. All categories and identified currencies remain in the full tables.",
        "- Final approved category consolidation is applied. Previous cleaned categories and unchanged historical screening flags remain traceable; sparse groups limit interpretation.", "",
        "## A. Descriptive statistics", "",
        f"Most frequent category: {top['category']} ({int(top['count'])} observations). "
        f"Most frequent observed condition: {mode['condition']} ({int(mode['count'])} observations).",
        f"Reported age: n={int(age['n'])}, missing={int(age['missing_age'])}, mean={age['mean']:.6f} years, "
        f"median={age['median']:.6f} years; range {age['minimum']:.6f}–{age['maximum']:.6f} years.",
        "", "| Currency | Records | Prices n | Mean | Median | Minimum | Maximum | Sample SD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in tables["price_descriptive_by_currency"].itertuples():
        sd = "undefined" if pd.isna(row.sample_std) else f"{row.sample_std:.4f}"
        lines.append(f"| {row.currency} | {row.records} | {row.n} | {row.mean:.4f} | {row.median:.4f} | {row.minimum:.4f} | {row.maximum:.4f} | {sd} |")
    lines += [
        "", f"Missing numeric prices: {summary['missing_price']}. Unknown currency: "
        f"{summary['unknown_currency_records']} records, including {summary['unknown_currency_numeric_prices']} with numeric prices.",
        "", "## B. Univariate analysis", "",
        "Figures 01–06 show category counts, full-range reported ages, condition frequencies including missing values, "
        "and currency-specific price histograms. Exact counts and percentages are in the category/condition CSV tables.",
        "", "## C. Bivariate analysis", "",
        "Figure 07 compares condition and price with cell n. Figure 08 plots reported age and price. "
        "Figure 09 compares category and price in ILS/USD. Figure 20 is the primary category–condition view; "
        "supplementary Figure 10 shows condition composition for every category "
        "using all records as each row's denominator. Figure 11 shows currency-specific rank correlations and pairwise n.",
        "Complete price_by_condition_currency.csv, price_by_category_currency.csv and category/condition tables "
        "cover every category/currency. Associations may reflect item-type mix, missingness and repeated listings.",
        "Condition–price boxplots use available condition/price pairs; missing-condition observations "
        "remain in the complete group tables and are shown as gray crosses where age and price are available in Figure 13.",
        "", "## D. Multivariate analysis", "",
        f"Figure 12 compares condition–price distributions within six categories in {summary['primary_multivariate_currency']}. "
        "Figure 13 shows age, condition and price in those same categories, retaining missing-condition observations "
        "as gray crosses. Discrete condition colors and marker shapes replace the previous color bar. "
        "Full tables provide category/currency/condition summaries, age–price rank associations "
        "stratified by condition/category/currency, and fixed age-band conditional comparisons.",
        "Reported-age bands are [0,1), [1,3), [3,5), [5,10), [10,infinity), plus Missing age. "
        "These derived analysis variables do not modify the source CSV.",
        "These are descriptive comparisons, not causal effects or universal valuation relationships.", "",
        "## Limitations and verification", "",
        "- All observation keys remain in record_availability.csv. Missingness limits a calculation's available "
        "sample rather than removing a source record.",
        "- Shared listings can overrepresent items and create dependent observations. Conflicting student ratings remain.",
        "- Currency assumptions, sparse groups, subjective condition ratings and unverified ages constrain interpretation.",
        "- The convenience sample does not establish population estimates, significance or causation.",
        "", "Run python phase3_eda.py and python -m unittest -v test_phase3.py. Execute assignment2_analysis.ipynb "
        "with python scripts/run_project.py for the complete assignment, or python scripts/phase3_eda.py for EDA only. "
        "Install requirements.txt; PHASE3_DEPENDENCIES can point to existing compatible Matplotlib dependencies.",
        "", "Automated checks:",
    ]
    lines += [f"- {name}: {status}" for name, status in summary["tests"].items()]
    lines += ["", "Figures:"] + [f"- [{Path(name).name}]({name})" for name in summary["figures"]]
    lines += ["", "## Visualization review and companion views", "",
        "Figure 03 pairs the original full-range, 40-bin linear histogram with an exact-age frequency panel "
        "for ages strictly above the observed 95th percentile (41 years): 68 observations at 37 distinct ages. "
        "The detail uses linear age and integer-count axes so even single observations are visible without "
        "histogram-bin dependence. The full panel retains all 1,416 available ages, including 16 zeros, "
        "and shows the mean and median. A log-age axis cannot directly include zeros; log1p would change "
        "age spacing, while log-count histograms complicate empty-bin interpretation and still depend on bins. "
        "The two-panel linear display therefore provides the clearest main-distribution/tail combination here. "
        "The P95 boundary is a display convention, not an outlier definition or data correction. "
        "Figure 15 remains the unchanged focused view of the complementary age ≤P95 region.",
        "All Section 4 A–D requirements retain their original statistical definitions and complete summary tables. "
        "Figures 02 and 10 now use three readable panels with consistent scales rather than one very tall chart. "
        "Figure 20 gives a stacked-percentage overview for the 15 largest categories; Figure 10 still covers all categories.",
        "Figure 14 is the single consolidated missing-values summary for core item/analysis fields, including zero-missing columns. "
        "Counts and percentages use all observations, not available-case denominators. Audit/provenance/original-value columns "
        "are excluded because they are not analytical item attributes. Missing image references differ from broken or unresolved "
        "references; this chart does not reassess image availability. Missing currency means unidentified currency. "
        "The source-only link and author-signature fields are excluded from the cleaned schema and EDA. "
        "All nine required attributes are included; useful provenance and audit fields remain outside this item-missingness chart.",
        "Figures 15–17 add upper-95th-percentile display windows, including boundary ties. Every panel states the cutoff, "
        "visible n and number above the window; visualization_windows.csv records exact boundaries. These are display-only views, "
        "not trimmed statistical estimates or outlier decisions. Figures 03, 05–06 and 08 retain the full ranges. "
        "Price focus is calculated separately per currency; scatterplot age focus uses available age/price pairs per currency.",
        "Figure 18 directly shows age versus ordinal condition using full-range age boxplots. Figure 19 displays all currency "
        "groups, including unidentified currency, explaining the coverage of price panels. Histogram mean/median markers refer "
        "to the original numerical scale; the log1p companion transforms marker positions, not the estimates.",
        "Missing condition is absent from condition-pair plots but retained in the dataset and composition tables. "
        "Category composition bars show sample sizes so sparse groups are not mistaken for precise population proportions. "
        "Figures 08/17 use larger outlined points and higher opacity without jitter. Figure 13 distinguishes ordinal "
        "conditions with both discrete colors and shapes, plus a labeled legend; exact coordinate overlaps may remain. "
        "No observation values, duplicate decisions or Phase 4 insight discovery are introduced. "
        "Primary figures are 01, 03, 04, 06–09, 11–14 and 20. Focused companions are 15–18; "
        "supplementary/reference figures are 02, 05, 10 and 19. All 20 remain available in the notebook."]
    lines += ["", f"Cleaned input SHA-256: {summary['cleaned_sha256']}", ""]
    (output / "PHASE_3.md").write_text("\n".join(lines), encoding="utf-8")


def build(project=Path("."), output=None):
    project = Path(project)
    output = Path(output) if output is not None else project / "phase3_outputs"
    output.mkdir(exist_ok=True)
    protect(project, output)
    frame, audit, digest = load_data(project)
    original = frame.copy(deep=True)
    tables = prepare_tables(frame)
    table_dir = output / "tables"
    table_dir.mkdir(exist_ok=True)
    figures, shown, primary, version = make_figures(frame, tables, output)
    for name, table in tables.items():
        table.to_csv(table_dir / f"{name}.csv", index=False, encoding="utf-8", float_format="%.12g")
    tests = validate(frame, tables, audit, project, output)
    tests["in_memory_values_unchanged"] = "PASS" if frame.equals(original) else "FAIL"
    tests["all_figures_created"] = "PASS" if len(figures) == 20 and all(
        (output / name).stat().st_size > 0 for name in figures) else "FAIL"
    tests["all_tables_reload"] = "PASS" if all(
        len(pd.read_csv(table_dir / f"{name}.csv", keep_default_na=False)) == len(table)
        for name, table in tables.items()) else "FAIL"
    if any(status != "PASS" for status in tests.values()):
        raise AssertionError(f"Phase 3 verification failed: {tests}")
    summary = {
        "phase": "3 EDA only", "records": len(frame), "students": int(frame.source_student_id.nunique()),
        "cleaned_sha256": digest, "category_count": int(frame.category.nunique()), "category_changes": audit["category_consolidation"]["changed_records"], "missing_price": int(frame.price.isna().sum()),
        "unknown_currency_records": int((frame.currency == "").sum()),
        "unknown_currency_numeric_prices": int(((frame.currency == "") & frame.price.notna()).sum()),
        "held_duplicate_records": sum(len(g["records"]) for g in audit["suspected_duplicate_groups_on_hold"]),
        "figures": figures, "figure_currencies": shown, "primary_multivariate_currency": primary,
        "tables": [f"tables/{name}.csv" for name in tables], "tests": tests,
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "matplotlib": version},
        "methodology": "Record-level descriptive EDA, per-currency prices, available cases; no cleaning or deletion",
    }
    for name, data in [("analysis_summary.json", summary), ("phase3_validation.json", tests)]:
        (output / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_report(summary, tables, output)
    protect(project, output)
    paths = [output / name for name in figures + summary["tables"]] + [
        output / "analysis_summary.json", output / "phase3_validation.json", output / "PHASE_3.md"]
    (output / "artifact_hashes.json").write_text(json.dumps({
        str(p.relative_to(output)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"EDA complete: {len(frame)} records, {len(tables)} tables, {len(figures)} figures, {len(tests)} checks PASS")
    return frame, tables, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    build(args.project_dir, args.output_dir)

