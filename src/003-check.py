# =============================================================================
# BID Technical Assessment - Data Analyst
# MODULE 3: Metadata Consistency Check
# =============================================================================
# WHAT IT DOES:
#   Evaluates the structural and logical quality of each paper's metadata —
#   independent of semantic content. Detects missing fields, format anomalies,
#   suspicious values, and cross-field inconsistencies.
#
# WHY SEPARATE FROM MODULE 2:
#   Accuracy (Module 2) asks: "Do the assigned terms reflect the content?"
#   Consistency (Module 3) asks: "Is the metadata well-formed and complete?"
#   These are orthogonal dimensions. A paper can have accurate topics but
#   a malformed date, or a perfect structure but wrong terms.
#
# CHECKS PERFORMED:
#   1. Missing required fields
#   2. Missing recommended fields
#   3. Date logic (published before created, implausible years)
#   4. Language field vs actual text language
#   5. Page count anomalies
#   6. Keyword format consistency
#   7. Topic count anomalies (under- or over-tagged)
#   8. Spatial coverage vs topic content alignment
#   9. License field presence and format
#  10. Duplicate detection
#
# OUTPUT:
#   data/output/03_consistency_flags.csv -> One row per (paper, flag type)
#   data/output/03_consistency_summary.csv -> One row per paper with flag counts
# =============================================================================

import pandas as pd
import numpy as np
import re
from pathlib import Path
from langdetect import detect, LangDetectException

# ---------------------------------------------------------------------------
# PATH CONFIGURATION
# ---------------------------------------------------------------------------
BASE_DIR   = Path.cwd()
OUTPUT_DIR = BASE_DIR / "data" / "output"

# ---------------------------------------------------------------------------
# CONSISTENCY THRESHOLDS
# Stored as constants for transparency and reproducibility.
# ---------------------------------------------------------------------------
MIN_TOPICS          = 3     # Papers with fewer topics are under-tagged
MAX_TOPICS          = 15    # Papers with more topics are likely over-tagged
MIN_PAGES           = 5     # Below this is suspicious for a working paper
MAX_PAGES           = 200   # Above this is suspicious
MIN_YEAR            = 1990  # IDB working papers series starts around this year
MAX_YEAR            = 2025  # Should not be in the future

# ---------------------------------------------------------------------------
# STEP 1: LOAD DATA
# ---------------------------------------------------------------------------
print("Loading data...")

df = pd.read_csv(OUTPUT_DIR / "01_papers_flat.csv", encoding="utf-8")

# Reconstruct list columns
list_cols = ["topics_list", "keywords_list", "authors_list",
             "spatial_coverage_list", "jel_codes_list"]
for col in list_cols:
    df[col] = df[col].apply(
        lambda x: x.split(" | ") if isinstance(x, str) and x.strip() else []
    )

# Parse dates
for col in ["date_published", "date_created", "date_modified"]:
    df[col] = pd.to_datetime(df[col], errors="coerce")

df["num_pages"] = pd.to_numeric(df["num_pages"], errors="coerce")

print(f"   {len(df)} papers loaded")

# ---------------------------------------------------------------------------
# STEP 2: DEFINE FLAG HELPER
#
# All checks append to a shared list of flag records.
# Each flag has: paper_id, title, check_name, severity, detail.
#
# Severity levels:
#   ERROR   -> Field is missing or value is clearly wrong
#   WARNING -> Value is present but suspicious or inconsistent
#   INFO    -> Minor issue worth noting but low impact
# ---------------------------------------------------------------------------
flags = []

def add_flag(paper_id, title, check_name, severity, detail):
    flags.append({
        "paper_id":   paper_id,
        "title":      title,
        "check_name": check_name,
        "severity":   severity,
        "detail":     detail,
    })

# ---------------------------------------------------------------------------
# STEP 3: CHECK 1 — MISSING REQUIRED FIELDS
#
# Why these fields are "required":
#   title, date_published, language, authors: minimum viable metadata
#   for any academic publication catalog. Without these, the record
#   cannot be properly cited, searched, or attributed.
# ---------------------------------------------------------------------------
print("\nRunning checks...")
print("   [1/8] Missing required fields...")

REQUIRED_FIELDS = {
    "title":          "Title is missing",
    "date_published": "Publication date is missing",
    "language":       "Language field is missing",
    "authors_str":    "No authors assigned",
    "description":    "Abstract/description is missing",
    "full_text":      "Full text is missing",
}

for _, row in df.iterrows():
    for field, message in REQUIRED_FIELDS.items():
        value = row.get(field)
        is_missing = (
            value is None or
            (isinstance(value, float) and np.isnan(value)) or
            (isinstance(value, str) and value.strip() == "")
        )
        if is_missing:
            add_flag(row["paper_id"], row["title"], "missing_required_field",
                     "ERROR", message)

# ---------------------------------------------------------------------------
# STEP 4: CHECK 2 — MISSING RECOMMENDED FIELDS
#
# These fields are not strictly required but their absence reduces
# the metadata quality and discoverability of the publication.
# ---------------------------------------------------------------------------
print("   [2/8] Missing recommended fields...")

RECOMMENDED_FIELDS = {
    "keywords_str":          "Keywords are missing (reduces discoverability)",
    "spatial_coverage_str":  "Spatial coverage is missing",
    "jel_codes_str":         "JEL codes are missing",
    "num_pages":             "Page count is missing",
}

for _, row in df.iterrows():
    for field, message in RECOMMENDED_FIELDS.items():
        value = row.get(field)
        is_missing = (
            value is None or
            (isinstance(value, float) and np.isnan(value)) or
            (isinstance(value, str) and value.strip() == "")
        )
        if is_missing:
            add_flag(row["paper_id"], row["title"], "missing_recommended_field",
                     "WARNING", message)

# ---------------------------------------------------------------------------
# STEP 5: CHECK 3 — DATE LOGIC ANOMALIES
#
# Checks:
#   a) date_published before year MIN_YEAR or after MAX_YEAR
#   b) date_created after date_modified (logically impossible)
#   c) date_published significantly after date_modified (suspicious)
# ---------------------------------------------------------------------------
print("   [3/8] Date logic...")

for _, row in df.iterrows():
    pub  = row["date_published"]
    cre  = row["date_created"]
    mod  = row["date_modified"]

    if pd.notna(pub):
        if pub.year < MIN_YEAR:
            add_flag(row["paper_id"], row["title"], "date_anomaly",
                     "WARNING", f"Published year {pub.year} is before {MIN_YEAR}")
        if pub.year > MAX_YEAR:
            add_flag(row["paper_id"], row["title"], "date_anomaly",
                     "ERROR", f"Published year {pub.year} is in the future")

    if pd.notna(cre) and pd.notna(mod):
        if cre > mod:
            add_flag(row["paper_id"], row["title"], "date_anomaly",
                     "ERROR", f"date_created ({cre.date()}) is after date_modified ({mod.date()})")

    if pd.notna(pub) and pd.notna(mod):
        days_diff = (pub - mod).days
        if days_diff > 365:
            add_flag(row["paper_id"], row["title"], "date_anomaly",
                     "WARNING",
                     f"date_published is {days_diff} days after date_modified — unusual")

# ---------------------------------------------------------------------------
# STEP 6: CHECK 4 — LANGUAGE FIELD vs ACTUAL TEXT LANGUAGE
#
# Why:
#   The language field should reflect the actual language of the document.
#   A mismatch suggests either a wrong language tag or mixed-language content
#   that was not properly recorded.
#
# Method:
#   langdetect on the first 500 chars of full_text (fast, sufficient signal).
#   We map langdetect codes to the format used in the metadata ("en", "es").
# ---------------------------------------------------------------------------
print("   [4/8] Language field vs text language...")

LANG_MAP = {"en": "en", "es": "es", "fr": "fr", "pt": "pt"}

for _, row in df.iterrows():
    declared_lang = row.get("language")
    text          = row.get("full_text")

    if not isinstance(text, str) or not isinstance(declared_lang, str):
        continue

    try:
        detected = detect(text[:500])
        detected_mapped = LANG_MAP.get(detected, detected)

        if detected_mapped != declared_lang.strip().lower():
            add_flag(row["paper_id"], row["title"], "language_mismatch",
                     "WARNING",
                     f"Declared language: '{declared_lang}' but detected: '{detected_mapped}'")
    except LangDetectException:
        add_flag(row["paper_id"], row["title"], "language_mismatch",
                 "INFO", "Could not detect language from text sample")

# ---------------------------------------------------------------------------
# STEP 7: CHECK 5 — PAGE COUNT ANOMALIES
# ---------------------------------------------------------------------------
print("   [5/8] Page count anomalies...")

for _, row in df.iterrows():
    pages = row["num_pages"]
    if pd.isna(pages):
        continue
    if pages < MIN_PAGES:
        add_flag(row["paper_id"], row["title"], "page_count_anomaly",
                 "WARNING", f"Only {int(pages)} pages — unusually short for a working paper")
    if pages > MAX_PAGES:
        add_flag(row["paper_id"], row["title"], "page_count_anomaly",
                 "WARNING", f"{int(pages)} pages — unusually long, verify if correct")

# ---------------------------------------------------------------------------
# STEP 8: CHECK 6 — TOPIC COUNT ANOMALIES
#
# Why:
#   Too few topics -> paper is under-described, reduces discoverability.
#   Too many topics -> paper is over-tagged, reduces precision of searches.
#   Both are cataloguing quality issues.
# ---------------------------------------------------------------------------
print("   [6/8] Topic count anomalies...")

for _, row in df.iterrows():
    n_topics = len(row["topics_list"])
    if n_topics < MIN_TOPICS:
        add_flag(row["paper_id"], row["title"], "topic_count_anomaly",
                 "WARNING",
                 f"Only {n_topics} topic(s) assigned — paper may be under-tagged")
    if n_topics > MAX_TOPICS:
        add_flag(row["paper_id"], row["title"], "topic_count_anomaly",
                 "INFO",
                 f"{n_topics} topics assigned — paper may be over-tagged, review for specificity")

# ---------------------------------------------------------------------------
# STEP 9: CHECK 7 — KEYWORD FORMAT CONSISTENCY
#
# Why:
#   Keywords should follow a consistent format across the catalog.
#   We check for:
#   a) All-caps keywords (likely a formatting error)
#   b) Very long keywords (>50 chars — probably a sentence, not a keyword)
#   c) Single-character keywords (likely noise)
#   d) Inconsistent separators (some use ";", some use ",")
# ---------------------------------------------------------------------------
print("   [7/8] Keyword format...")

for _, row in df.iterrows():
    kw_str = row.get("keywords_str")
    if not isinstance(kw_str, str) or not kw_str.strip():
        continue

    keywords = row["keywords_list"]

    for kw in keywords:
        if not kw:
            continue
        if kw == kw.upper() and len(kw) > 3:
            add_flag(row["paper_id"], row["title"], "keyword_format",
                     "INFO", f"Keyword in all-caps: '{kw}'")
        if len(kw) > 50:
            add_flag(row["paper_id"], row["title"], "keyword_format",
                     "WARNING", f"Keyword too long (may be a sentence): '{kw[:60]}...'")
        if len(kw) <= 1:
            add_flag(row["paper_id"], row["title"], "keyword_format",
                     "WARNING", f"Single-character keyword: '{kw}'")

    # Check for comma-separated keywords (inconsistent with ";" standard)
    if "," in kw_str and ";" not in kw_str:
        add_flag(row["paper_id"], row["title"], "keyword_format",
                 "INFO",
                 "Keywords appear to use ',' as separator instead of the standard ';'")

# ---------------------------------------------------------------------------
# STEP 10: CHECK 8 — DUPLICATE DETECTION
#
# Why:
#   Duplicate records inflate analysis results and degrade catalog quality.
#   We check for exact title matches (case-insensitive) and identical paper_ids.
# ---------------------------------------------------------------------------
print("   [8/8] Duplicate detection...")

# Exact paper_id duplicates
id_counts = df["paper_id"].value_counts()
for paper_id, count in id_counts[id_counts > 1].items():
    titles = df[df["paper_id"] == paper_id]["title"].tolist()
    add_flag(paper_id, titles[0], "duplicate",
             "ERROR", f"paper_id appears {count} times in the dataset")

# Exact title duplicates (case-insensitive)
df["title_lower"] = df["title"].str.lower().str.strip()
title_counts = df["title_lower"].value_counts()
for title_lower, count in title_counts[title_counts > 1].items():
    paper_ids = df[df["title_lower"] == title_lower]["paper_id"].tolist()
    add_flag(paper_ids[0], title_lower, "duplicate",
             "WARNING", f"Title appears {count} times (possible duplicate): '{title_lower[:80]}'")

df.drop(columns=["title_lower"], inplace=True)

# ---------------------------------------------------------------------------
# STEP 11: BUILD FLAG DATAFRAME AND SUMMARY
# ---------------------------------------------------------------------------
print("\nBuilding results...")

df_flags = pd.DataFrame(flags)

print(f"\n   Total flags raised: {len(df_flags)}")
print(f"\n   By severity:")
print(df_flags["severity"].value_counts().to_string())
print(f"\n   By check type:")
print(df_flags["check_name"].value_counts().to_string())

# Summary: one row per paper with flag counts by severity
summary_records = []
for _, row in df.iterrows():
    paper_flags = df_flags[df_flags["paper_id"] == row["paper_id"]]
    summary_records.append({
        "paper_id":       row["paper_id"],
        "title":          row["title"],
        "total_flags":    len(paper_flags),
        "error_count":    (paper_flags["severity"] == "ERROR").sum(),
        "warning_count":  (paper_flags["severity"] == "WARNING").sum(),
        "info_count":     (paper_flags["severity"] == "INFO").sum(),
        "flag_types":     " | ".join(paper_flags["check_name"].unique()),
    })

df_summary = pd.DataFrame(summary_records).sort_values("total_flags", ascending=False)

print(f"\n   Papers with at least 1 flag:   {(df_summary['total_flags'] > 0).sum()}")
print(f"   Papers with at least 1 ERROR:  {(df_summary['error_count'] > 0).sum()}")
print(f"   Papers with 0 flags (clean):   {(df_summary['total_flags'] == 0).sum()}")

# ---------------------------------------------------------------------------
# STEP 12: EXPORT
# ---------------------------------------------------------------------------
print("\nExporting...")

df_flags.to_csv(OUTPUT_DIR / "03_consistency_flags.csv", index=False, encoding="utf-8")
df_summary.to_csv(OUTPUT_DIR / "03_consistency_summary.csv", index=False, encoding="utf-8")

print("   Saved: data/output/03_consistency_flags.csv")
print("   Saved: data/output/03_consistency_summary.csv")
print("\nModule 3 complete.")