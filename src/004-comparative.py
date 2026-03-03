# =============================================================================
# BID Technical Assessment - Data Analyst
# MODULE 4: Build Comparative Metadata Dataset
# =============================================================================
# WHAT IT DOES:
#   Assembles the final comparative dataset by joining outputs from all
#   previous modules into a single structured file that shows, for each paper:
#     - Original metadata
#     - Accuracy scores per term (from Module 2)
#     - Suggested terms to add (from Module 2)
#     - Suggested terms to remove (from Module 2, low-scoring terms)
#     - Consistency flags (from Module 3)
#
# WHY THIS IS THE CORE DELIVERABLE:
#   The assessment explicitly asks for a dataset that compares original
#   metadata vs suggested metadata. This module produces exactly that —
#   one row per paper with a clear before/after view plus supporting scores.
#
# TWO OUTPUT LEVELS:
#   Paper-level  -> One row per paper (executive summary view)
#   Term-level   -> One row per (paper, term) with full scoring detail
#
# OUTPUT:
#   data/output/04_comparative_dataset.csv      -> Paper-level (main deliverable)
#   data/output/04_comparative_dataset_terms.csv -> Term-level (full detail)
# =============================================================================

import pandas as pd
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# PATH CONFIGURATION
# ---------------------------------------------------------------------------
BASE_DIR   = Path.cwd()
OUTPUT_DIR = BASE_DIR / "data" / "output"

# ---------------------------------------------------------------------------
# THRESHOLDS (must match Module 2 values for consistency)
# ---------------------------------------------------------------------------
THRESHOLD_CORRECT   = 0.35
THRESHOLD_MARGINAL  = 0.20
MIN_SCORE_TO_KEEP   = 0.20   # Terms below this are flagged for removal

# ---------------------------------------------------------------------------
# STEP 1: LOAD ALL MODULE OUTPUTS
# ---------------------------------------------------------------------------
print("Loading module outputs...")

# Module 1: flat papers
df_papers = pd.read_csv(OUTPUT_DIR / "01_papers_flat.csv", encoding="utf-8")

list_cols = ["topics_list", "keywords_list", "authors_list",
             "spatial_coverage_list", "jel_codes_list"]
for col in list_cols:
    df_papers[col] = df_papers[col].apply(
        lambda x: x.split(" | ") if isinstance(x, str) and x.strip() else []
    )

# Module 2: term scores and suggestions
df_scores      = pd.read_csv(OUTPUT_DIR / "02_term_scores.csv", encoding="utf-8")
df_suggestions = pd.read_csv(OUTPUT_DIR / "02_suggested_terms.csv", encoding="utf-8")

# Module 3: consistency flags and summary
df_flags   = pd.read_csv(OUTPUT_DIR / "03_consistency_flags.csv", encoding="utf-8")
df_conssum = pd.read_csv(OUTPUT_DIR / "03_consistency_summary.csv", encoding="utf-8")

print(f"   {len(df_papers)} papers")
print(f"   {len(df_scores)} term score records")
print(f"   {len(df_suggestions)} suggestion records")
print(f"   {len(df_flags)} consistency flags")

# ---------------------------------------------------------------------------
# STEP 2: BUILD TERM-LEVEL COMPARATIVE TABLE
#
# This is the granular view: one row per (paper, term).
# Each row shows the original term, its score, verdict, and whether
# it is recommended to keep, review, or remove.
#
# Recommendation logic:
#   KEEP    -> score >= THRESHOLD_CORRECT (strong semantic support)
#   REVIEW  -> THRESHOLD_MARGINAL <= score < THRESHOLD_CORRECT (weak support)
#   REMOVE  -> score < THRESHOLD_MARGINAL (no semantic support)
# ---------------------------------------------------------------------------
print("\nBuilding term-level comparative table...")

def assign_recommendation(verdict):
    if verdict == "CORRECT":
        return "KEEP"
    elif verdict == "MARGINAL":
        return "REVIEW"
    else:
        return "REMOVE"

df_terms = df_scores.copy()
df_terms["recommendation"] = df_terms["verdict"].apply(assign_recommendation)

# Add paper language and date for context
meta_cols = df_papers[["paper_id", "language", "date_published",
                         "num_pages", "peer_reviewed"]].copy()
df_terms = df_terms.merge(meta_cols, on="paper_id", how="left")

print(f"   Term-level table: {len(df_terms)} rows x {len(df_terms.columns)} columns")
print(f"\n   Recommendation breakdown:")
print(df_terms["recommendation"].value_counts().to_string())

# ---------------------------------------------------------------------------
# STEP 3: BUILD PAPER-LEVEL SUMMARY
#
# For each paper, we collapse all term-level information into summary fields:
#   - accuracy_score: % of terms that are CORRECT (main accuracy metric)
#   - terms_to_keep, terms_to_review, terms_to_remove: pipe-separated lists
#   - suggested_terms_to_add: top missing terms from KeyBERT
#   - consistency flags summary from Module 3
# ---------------------------------------------------------------------------
print("\nBuilding paper-level comparative table...")

paper_records = []

for _, paper in df_papers.iterrows():
    pid = paper["paper_id"]

    # --- Accuracy metrics from Module 2 ---
    paper_terms = df_terms[df_terms["paper_id"] == pid]

    n_total    = len(paper_terms)
    n_correct  = (paper_terms["verdict"] == "CORRECT").sum()
    n_marginal = (paper_terms["verdict"] == "MARGINAL").sum()
    n_incorrect= (paper_terms["verdict"] == "INCORRECT").sum()

    # Accuracy score: fraction of terms with strong semantic support
    # Why this formula: penalizes incorrect terms without double-penalizing
    # marginal ones. A paper where all terms are CORRECT scores 1.0.
    accuracy_score = round(n_correct / n_total, 4) if n_total > 0 else None

    # Categorized term lists (pipe-separated for CSV compatibility)
    terms_keep   = " | ".join(paper_terms[paper_terms["recommendation"] == "KEEP"]["term"].tolist())
    terms_review = " | ".join(paper_terms[paper_terms["recommendation"] == "REVIEW"]["term"].tolist())
    terms_remove = " | ".join(paper_terms[paper_terms["recommendation"] == "REMOVE"]["term"].tolist())

    # --- Suggested missing terms from Module 2 ---
    paper_suggestions = df_suggestions[
        (df_suggestions["paper_id"] == pid) &
        (df_suggestions["is_missing"] == True)
    ].sort_values("relevance_score", ascending=False)

    # Top 5 missing terms by relevance score
    top_missing = " | ".join(paper_suggestions.head(5)["suggested_term"].tolist())

    # --- Consistency flags from Module 3 ---
    paper_flags   = df_flags[df_flags["paper_id"] == pid]
    paper_conssum = df_conssum[df_conssum["paper_id"] == pid]

    error_count   = int(paper_conssum["error_count"].values[0])   if len(paper_conssum) > 0 else 0
    warning_count = int(paper_conssum["warning_count"].values[0]) if len(paper_conssum) > 0 else 0
    info_count    = int(paper_conssum["info_count"].values[0])    if len(paper_conssum) > 0 else 0

    # Concatenate all flag details for this paper
    flag_details = " | ".join(paper_flags["detail"].tolist()) if len(paper_flags) > 0 else ""

    # --- Overall metadata quality score ---
    # Composite score combining accuracy + consistency penalty.
    # Formula:
    #   base_score   = accuracy_score (0 to 1)
    #   error_penalty   = 0.05 per ERROR flag
    #   warning_penalty = 0.02 per WARNING flag
    # Capped at 0 (cannot be negative).
    #
    # Why this formula:
    #   Gives a single number that reflects both semantic quality (accuracy)
    #   and structural quality (consistency). Errors are penalized more than
    #   warnings because they represent actual data problems, not just
    #   recommendations. The weights are conservative to avoid over-penalizing
    #   papers with many small warnings.
    if accuracy_score is not None:
        quality_score = max(0.0, round(
            accuracy_score - (error_count * 0.05) - (warning_count * 0.02), 4
        ))
    else:
        quality_score = None

    paper_records.append({
        # IDENTIFIERS
        "paper_id":              pid,
        "title":                 paper["title"],
        "language":              paper.get("language"),
        "date_published":        paper.get("date_published"),
        "authors":               paper.get("authors_str"),

        # ORIGINAL METADATA COUNTS
        "original_topic_count":    len(paper["topics_list"]),
        "original_keyword_count":  len(paper["keywords_list"]),
        "original_jel_count":      len(paper["jel_codes_list"]),

        # ACCURACY METRICS
        "n_terms_evaluated":     n_total,
        "n_correct":             int(n_correct),
        "n_marginal":            int(n_marginal),
        "n_incorrect":           int(n_incorrect),
        "accuracy_score":        accuracy_score,

        # TERM RECOMMENDATIONS (original metadata)
        "terms_to_keep":         terms_keep,
        "terms_to_review":       terms_review,
        "terms_to_remove":       terms_remove,

        # SUGGESTED NEW TERMS (missing concepts)
        "suggested_terms_to_add": top_missing,
        "n_suggested_missing":    len(paper_suggestions),

        # CONSISTENCY FLAGS
        "consistency_errors":    error_count,
        "consistency_warnings":  warning_count,
        "consistency_info":      info_count,
        "consistency_flag_details": flag_details,

        # COMPOSITE QUALITY SCORE
        "metadata_quality_score": quality_score,
    })

df_comparative = pd.DataFrame(paper_records)

# Sort by quality score ascending so worst papers appear first
df_comparative = df_comparative.sort_values("metadata_quality_score", ascending=True)

# ---------------------------------------------------------------------------
# STEP 4: PRINT SUMMARY STATISTICS
# ---------------------------------------------------------------------------
print("\n" + "="*55)
print("COMPARATIVE DATASET SUMMARY")
print("="*55)

print(f"\nTotal papers analyzed: {len(df_comparative)}")

print(f"\n--- Accuracy ---")
print(f"  Mean accuracy score:    {df_comparative['accuracy_score'].mean():.3f}")
print(f"  Median accuracy score:  {df_comparative['accuracy_score'].median():.3f}")
print(f"  Min accuracy score:     {df_comparative['accuracy_score'].min():.3f}")
print(f"  Max accuracy score:     {df_comparative['accuracy_score'].max():.3f}")
print(f"  Papers > 0.35 accuracy: {(df_comparative['accuracy_score'] > 0.35).sum()}")
print(f"  Papers < 0.20 accuracy: {(df_comparative['accuracy_score'] < 0.20).sum()}")

print(f"\n--- Term Recommendations ---")
print(f"  Total terms to KEEP:    {df_terms[df_terms['recommendation']=='KEEP'].shape[0]}")
print(f"  Total terms to REVIEW:  {df_terms[df_terms['recommendation']=='REVIEW'].shape[0]}")
print(f"  Total terms to REMOVE:  {df_terms[df_terms['recommendation']=='REMOVE'].shape[0]}")
print(f"  Total missing terms suggested: {df_suggestions['is_missing'].sum()}")

print(f"\n--- Consistency ---")
print(f"  Papers with 0 flags:    {(df_comparative['consistency_errors'] + df_comparative['consistency_warnings'] == 0).sum()}")
print(f"  Papers with errors:     {(df_comparative['consistency_errors'] > 0).sum()}")
print(f"  Papers with warnings:   {(df_comparative['consistency_warnings'] > 0).sum()}")

print(f"\n--- Composite Quality Score ---")
print(f"  Mean quality score:     {df_comparative['metadata_quality_score'].mean():.3f}")
print(f"  Papers scoring > 0.7:   {(df_comparative['metadata_quality_score'] > 0.7).sum()}")
print(f"  Papers scoring < 0.4:   {(df_comparative['metadata_quality_score'] < 0.4).sum()}")

print(f"\n--- Top 5 papers needing most attention ---")
cols_preview = ["title", "accuracy_score", "n_incorrect",
                "consistency_errors", "metadata_quality_score"]
print(df_comparative[cols_preview].head(5).to_string(index=False))

# ---------------------------------------------------------------------------
# STEP 5: EXPORT
# ---------------------------------------------------------------------------
print("\nExporting...")

df_comparative.to_csv(
    OUTPUT_DIR / "04_comparative_dataset.csv", index=False, encoding="utf-8"
)
df_terms.to_csv(
    OUTPUT_DIR / "04_comparative_dataset_terms.csv", index=False, encoding="utf-8"
)

print("   Saved: data/output/04_comparative_dataset.csv")
print("   Saved: data/output/04_comparative_dataset_terms.csv")
print("\nModule 4 complete.")