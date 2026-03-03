# =============================================================================
# BID Technical Assessment - Data Analyst
# MODULE 1: Load, Flatten, and Resolve IDs
# =============================================================================
# WHAT IT DOES:
#   Loads both JSONs, builds an ID->label lookup dictionary from the taxonomy,
#   and flattens each paper into a readable tabular record.
#
# WHY THIS IS THE FIRST STEP:
#   Both JSONs use JSON-LD (Linked Data), where fields like authors, topics,
#   and countries are stored as URLs/IDs, not readable text. Before any NLP
#   analysis, we need a flat table with actual text in every field.
#
# OUTPUT:
#   data/output/01_papers_flat.csv     -> The tabular record 
# =============================================================================

import json
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# PATH CONFIGURATION
# ---------------------------------------------------------------------------
BASE_DIR   = Path.cwd()
RAW_DIR    = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Quick sanity check - confirm paths are correct before proceeding
print("BASE_DIR:", BASE_DIR)
print("RAW_DIR: ", RAW_DIR)
print("OUTPUT_DIR:", OUTPUT_DIR)

# ---------------------------------------------------------------------------
# STEP 1: LOAD THE JSONs
#
# Why encoding="utf-8":
#   Documents contain accented characters and special symbols.
#   Without this, Python uses the system encoding (cp1252 on Windows)
#   and raises a UnicodeDecodeError.
#
# Why ["@graph"]:
#   Both files follow the JSON-LD standard. The actual content lives under
#   the "@graph" key; the "@context" key just declares namespace prefixes.
# ---------------------------------------------------------------------------
print("\nLoading data...")

with open(RAW_DIR / "working_papers_metadata.json", encoding="utf-8") as f:
    papers_raw = json.load(f)["@graph"]

with open(RAW_DIR / "taxonomy_labels.json", encoding="utf-8") as f:
    taxonomy_raw = json.load(f)["@graph"]

print(f"   {len(papers_raw)} papers loaded")
print(f"   {len(taxonomy_raw)} taxonomy entries loaded")

# ---------------------------------------------------------------------------
# STEP 2: BUILD THE ID -> LABEL LOOKUP DICTIONARY
#
# Why:
#   The taxonomy has 1,163 entries. Each has a @id (URL) and labels in
#   multiple languages (en, es, fr, pt). We build a dict for O(1) lookups
#   instead of scanning the full list for every paper field we resolve.
#
# Language strategy:
#   We prefer English ("en") since most papers are in English.
#   If no English label exists, we fall back to the first available one.
#
# We also build id_to_scheme to know the entity type of each ID
#   (e.g. IdBTopics, IdBAuthors, IdBCountries) — useful for consistency checks.
# ---------------------------------------------------------------------------
print("\nBuilding taxonomy dictionary...")

def extract_label(entry, preferred_lang="en"):
    """
    Extracts the preferred label from a taxonomy entry.

    Expected structure of skos:prefLabel:
        - List of {"@value": "...", "@language": "..."} (most common)
        - Simple dict {"@value": "..."}  (some entries)
    """
    labels = entry.get("skos:prefLabel", [])
    if isinstance(labels, list):
        # Try preferred language first
        for lbl in labels:
            if isinstance(lbl, dict) and lbl.get("@language") == preferred_lang:
                return lbl.get("@value")
        # Fallback: return first available
        for lbl in labels:
            if isinstance(lbl, dict) and lbl.get("@value"):
                return lbl.get("@value")
    elif isinstance(labels, dict):
        return labels.get("@value")
    return None


def get_scheme(entry):
    """
    Extracts the scheme name (entity type) from a taxonomy entry.
    Examples: IdBTopics, IdBAuthors, IdBCountries, IdBDepartments
    """
    scheme = entry.get("skos:inScheme", {})
    if isinstance(scheme, dict):
        return scheme.get("@id", "").split("/")[-1]
    return None


id_to_label  = {}
id_to_scheme = {}

for entry in taxonomy_raw:
    entry_id = entry.get("@id")
    label    = extract_label(entry)
    scheme   = get_scheme(entry)
    if entry_id and label:
        id_to_label[entry_id] = label
    if entry_id and scheme:
        id_to_scheme[entry_id] = scheme

print(f"   {len(id_to_label)} IDs mapped to labels")

# ---------------------------------------------------------------------------
# STEP 3: HELPER FUNCTIONS TO RESOLVE JSON-LD FIELDS
#
# JSON-LD fields come in four possible formats:
#   a) {"@value": "text"}                     -> simple text field
#   b) {"@value": "text", "@language": "en"}  -> text with language tag
#   c) {"@id": "http://..."}                  -> reference to one entity
#   d) [{"@id": "..."}, {"@id": "..."}]       -> reference to N entities
#
# Why " | " as separator for multi-valued string fields:
#   More readable than comma since labels themselves may contain commas.
#   Still easy to split programmatically when needed.
# ---------------------------------------------------------------------------

def get_text_value(field_value):
    """Extracts plain text from a @value field (with or without @language)."""
    if field_value is None:
        return None
    if isinstance(field_value, dict):
        return field_value.get("@value")
    if isinstance(field_value, str):
        return field_value
    return None


def resolve_id_field(field_value):
    """
    Resolves one or more @id references to their readable labels.
    Returns a single string with labels joined by ' | '.
    Used for CSV output and the final report.
    """
    if field_value is None:
        return None
    if isinstance(field_value, dict):
        return id_to_label.get(field_value.get("@id"))
    if isinstance(field_value, list):
        resolved = [
            id_to_label.get(item["@id"], item["@id"])
            for item in field_value
            if isinstance(item, dict) and "@id" in item
        ]
        return " | ".join(resolved) if resolved else None
    return None


def resolve_id_list(field_value):
    """
    Same as resolve_id_field but returns a Python list instead of a string.
    Used in NLP modules where we need to iterate over terms individually
    and compute a similarity score for each one.
    """
    if field_value is None:
        return []
    if isinstance(field_value, dict) and "@id" in field_value:
        ids = [field_value["@id"]]
    elif isinstance(field_value, list):
        ids = [item["@id"] for item in field_value
               if isinstance(item, dict) and "@id" in item]
    else:
        return []
    return [id_to_label.get(i, i) for i in ids]


# ---------------------------------------------------------------------------
# STEP 4: MAIN FLATTENING FUNCTION
#
# Column naming conventions:
#   field_str  -> string with " | " separator, for CSV and reporting
#   field_list -> Python list, for NLP analysis in Module 2
#
# Why keep both versions:
#   CSV format requires strings. NLP analysis needs lists to score each
#   taxonomy term individually against the document text.
# ---------------------------------------------------------------------------

def flatten_paper(paper):
    """Flattens a JSON-LD paper into a flat dict with readable fields."""
    keywords_raw = get_text_value(paper.get("schema:keywords"))

    return {
        # IDENTIFIER
        "paper_id":              paper.get("@id"),

        # PLAIN TEXT FIELDS
        "title":                 get_text_value(paper.get("schema:name")),
        "language":              get_text_value(paper.get("schema:inLanguage")),
        "description":           get_text_value(paper.get("schema:description")),
        "keywords_str":          keywords_raw,
        "full_text":             get_text_value(paper.get("schema:text")),
        "num_pages":             get_text_value(paper.get("schema:numberOfPages")),
        "license":               paper.get("schema:license", {}).get("@id"),

        # DATES
        "date_published":        get_text_value(paper.get("schema:datePublished")),
        "date_created":          get_text_value(paper.get("schema:dateCreated")),
        "date_modified":         get_text_value(paper.get("schema:dateModified")),

        # BOOLEAN
        "peer_reviewed":         paper.get("idb:peerReviewed", {}).get("@value"),

        # ID FIELDS - string version (for CSV and report)
        "authors_str":           resolve_id_field(paper.get("schema:author")),
        "topics_str":            resolve_id_field(paper.get("schema:about")),
        "spatial_coverage_str":  resolve_id_field(paper.get("schema:spatialCoverage")),
        "org_unit_str":          resolve_id_field(paper.get("idb:orgUnit")),
        "publisher_str":         resolve_id_field(paper.get("schema:publisher")),
        "jel_codes_str":         resolve_id_field(paper.get("idb:jelCode")),
        "knowledge_category":    resolve_id_field(paper.get("idb:knowledgeProductCategory")),
        "operation_id":          paper.get("idb:operation", {}).get("@id"),

        # ID FIELDS - list version (for NLP in Module 2)
        # These columns hold Python lists of resolved labels.
        # Module 2 will compute a semantic similarity score for each term.
        "authors_list":          resolve_id_list(paper.get("schema:author")),
        "topics_list":           resolve_id_list(paper.get("schema:about")),
        "spatial_coverage_list": resolve_id_list(paper.get("schema:spatialCoverage")),
        "jel_codes_list":        resolve_id_list(paper.get("idb:jelCode")),

        # KEYWORDS AS LIST
        # Raw keywords come as a semicolon-separated string -> split for NLP.
        "keywords_list": [
            kw.strip() for kw in keywords_raw.split(";") if kw.strip()
        ] if keywords_raw else [],
    }


# ---------------------------------------------------------------------------
# STEP 5: APPLY TO ALL PAPERS AND BUILD DATAFRAME
# ---------------------------------------------------------------------------
print("\nFlattening papers...")
records = [flatten_paper(paper) for paper in papers_raw]
df = pd.DataFrame(records)
print(f"   DataFrame: {df.shape[0]} rows x {df.shape[1]} columns")

# ---------------------------------------------------------------------------
# STEP 6: TYPE CLEANUP
#
# Why:
#   - Date strings -> datetime: enables time-based filtering and calculations
#   - num_pages string -> Int64: enables numeric stats; Int64 supports NaN
#   - errors="coerce": unexpected values become NaT/NaN instead of crashing
# ---------------------------------------------------------------------------
print("Cleaning types...")
df["date_published"] = pd.to_datetime(df["date_published"], errors="coerce")
df["date_created"]   = pd.to_datetime(df["date_created"],   errors="coerce")
df["date_modified"]  = pd.to_datetime(df["date_modified"],  errors="coerce")
df["num_pages"]      = pd.to_numeric(df["num_pages"], errors="coerce").astype("Int64")

# ---------------------------------------------------------------------------
# STEP 7: QUICK DIAGNOSTIC
# Prints a completeness summary to validate the load before proceeding.
# ---------------------------------------------------------------------------
print("\nDataset diagnostic:")
print(f"   Total papers:             {len(df)}")
print(f"   With full text:           {df['full_text'].notna().sum()}")
print(f"   With description:         {df['description'].notna().sum()}")
print(f"   With assigned topics:     {df['topics_list'].apply(len).gt(0).sum()}")
print(f"   With keywords:            {df['keywords_list'].apply(len).gt(0).sum()}")
print(f"   With spatial coverage:    {df['spatial_coverage_list'].apply(len).gt(0).sum()}")
print(f"   Peer reviewed:            {df['peer_reviewed'].sum()}")
print(f"   Avg topics per paper:     {df['topics_list'].apply(len).mean():.1f}")
print(f"   Avg keywords per paper:   {df['keywords_list'].apply(len).mean():.1f}")

# ---------------------------------------------------------------------------
# STEP 8: EXPORT
#
# CSV:
#   Human-readable, opens in Excel.
#   List columns are converted to " | " strings since CSV cannot store lists.
#
# Parquet:
#   Used by downstream modules (faster reads, preserves Python lists,
#   datetime types, and nullable Int64 without any conversion needed).
# ---------------------------------------------------------------------------
print("\nExporting...")

df_csv = df.copy()
list_cols = ["authors_list", "topics_list", "spatial_coverage_list",
             "jel_codes_list", "keywords_list"]
for col in list_cols:
    df_csv[col] = df_csv[col].apply(lambda x: " | ".join(x) if x else "")

df_csv.to_csv(OUTPUT_DIR / "01_papers_flat.csv", index=False, encoding="utf-8")

print("   Saved: data/output/01_papers_flat.csv")
print("\nModule 1 complete.")