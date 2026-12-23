# Second-Hand Marketplace Data Analysis

> **Status: Work in progress.** Data integration, cleaning, exploratory analysis, and initial insights have been completed. Additional project phases are still in progress; future work has not yet been implemented.

## Overview

This collaborative university project brings together student-collected second-hand marketplace listings into a unified dataset for data-quality assessment and exploratory analysis. The team integrated **1,801 submitted observations from 120 students**, traced records to their sources, documented cleaning decisions, and examined how reported item characteristics relate to price.

## Work completed

- Integrated heterogeneous CSV and Excel submissions, documented source selection, and retained record-level provenance.
- Investigated missing values, inconsistent currency and category labels, malformed CSV rows, potentially duplicated listings, invalid entries, and outliers.
- Consolidated 84 historical category labels into 25 final analytical categories while keeping category decisions traceable.
- Produced descriptive statistics and univariate, bivariate, and multivariate visualizations, including currency-specific price summaries and Spearman rank correlations.
- Interpreted five data-supported insights and documented limitations, including missing information, subjective condition ratings, and uncertain image associations.

## Technologies

Python, Jupyter Notebook, pandas, NumPy, Matplotlib, and openpyxl.

## Repository contents and reproduction

- `assignment2_analysis.ipynb` — the project notebook with saved outputs and interpretations.
- `assignment2_report.pdf` — the project report.
- `marketplace_raw.csv` and `marketplace_cleaned.csv` — the integrated and cleaned data files.
- `notebook_dependencies/` — supporting scripts, tests, and category configuration copied from the final submission.

The original class-submission archive is not included in this repository. **Opening saved notebook outputs does not require the archive, but running the entire notebook does.** The full pipeline also needs additional runtime files and a RAR-capable `tar`. See `notebook_dependencies/requirements.txt` for Python dependencies. The data files, notebook outputs, report and configuration contain source-derived details; this is not an anonymized dataset. Do not treat this repository as a standalone reproducible package without the original archive.

## Collaboration and limitations

This was a collaborative assignment. The observations are student-submitted listings, not verified unique physical items. Potential duplicates remain and no causal conclusion is claimed from the exploratory correlations. The large original submission archive includes student-contributed material and is not published here.
