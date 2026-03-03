# IDB Working Papers — Metadata Quality Assessment
**Technical Report**
*Prepared: March 03, 2026*

---

## Table of Contents
1. [Executive Summary](#1-executive-summary)
2. [Methodology](#2-methodology)
3. [Accuracy Framework](#3-accuracy-framework)
4. [Key Findings](#4-key-findings)
5. [Consistency Analysis](#5-consistency-analysis)
6. [Scalability Proposal](#6-scalability-proposal)
7. [Conclusions and Recommendations](#7-conclusions-and-recommendations)

---

## 1. Executive Summary

This report presents a programmatic evaluation of metadata quality for **150 IDB Working Papers**.
The analysis covers two dimensions:

- **Semantic Accuracy**: whether assigned taxonomy terms reflect actual document content
- **Structural Consistency**: whether metadata fields are complete, correctly formatted, and logically coherent

### Key Numbers at a Glance

| Metric | Value |
|--------|-------|
| Papers analyzed | 150 |
| Mean accuracy score | 0.478 |
| Terms flagged for removal | 436 (17.7% of all assigned terms) |
| Missing concepts detected | 1095 |
| Papers with consistency flags | 45 |
| Mean composite quality score | 0.468 |
| Papers scoring below 0.4 quality | 59 (39.3%) |

The catalog shows **systematic under-tagging** (7.3 missing concepts per paper on average)
and **moderate over-tagging** with terms that lack textual support. Structural quality is
generally good but keyword formatting is inconsistently applied across the catalog.

---

## 2. Methodology

### 2.1 Data Sources

| File | Description | Records |
|------|-------------|---------|
| `working_papers_metadata.json` | Working paper metadata in JSON-LD format | 150 papers |
| `taxonomy_labels.json` | IDB taxonomy dictionary (multilingual) | 1,163 entries |

### 2.2 Pipeline Architecture

The analysis was implemented as a 5-module Python pipeline:
```
Module 1: Load & Flatten    → Resolve JSON-LD IDs to readable labels
Module 2: NLP Analysis      → Semantic scoring + missing term extraction
Module 3: Consistency Check → Structural validation across 8 check types
Module 4: Comparative Dataset → Assemble all outputs into final dataset
Module 5: Technical Report  → This document
```

### 2.3 NLP Model Choice

**Model**: `paraphrase-multilingual-MiniLM-L12-v2` (Sentence Transformers)

This model was selected over alternatives for the following reasons:

| Criterion | MiniLM (chosen) | TF-IDF | spaCy en_core |
|-----------|----------------|--------|----------------|
| Multilingual (EN/ES/FR/PT) | ✅ Yes | ❌ No | ❌ No |
| Captures semantic meaning | ✅ Yes | ❌ No (lexical only) | ⚠️ Partial |
| Works on short phrases vs long text | ✅ Yes | ⚠️ Degrades | ✅ Yes |
| No GPU required | ✅ Yes | ✅ Yes | ✅ Yes |
| Suitable for 13,000+ doc scaling | ✅ Yes | ✅ Yes | ⚠️ Slower |

IDB documents mix English, Spanish, and Portuguese. A multilingual model is not optional
for this corpus — it is a correctness requirement.

### 2.4 Missing Term Extraction

**Tool**: KeyBERT with Maximal Marginal Relevance (MMR)

KeyBERT extracts keyphrases by finding n-grams (1–3 words) whose embeddings are most
similar to the document embedding. MMR (diversity=0.5) ensures suggestions are
semantically diverse rather than near-duplicate variations of the same concept.

A suggestion is flagged as **missing** if it does not overlap (substring match) with
any existing taxonomy term for that paper.

---

## 3. Accuracy Framework

### 3.1 Definition of Accuracy

> A taxonomy term is **accurate** if there is sufficient semantic evidence in the
> document text to support its assignment.

"Sufficient evidence" is operationalized as cosine similarity between:
- The sentence embedding of the document (title + description + first ~750 words of text)
- The sentence embedding of the taxonomy term

### 3.2 Scoring Thresholds

| Score Range | Verdict | Recommendation | Interpretation |
|-------------|---------|----------------|----------------|
| ≥ 0.35 | CORRECT | KEEP | Strong semantic alignment with document content |
| 0.20 – 0.34 | MARGINAL | REVIEW | Weak alignment; may be valid but warrants human review |
| < 0.20 | INCORRECT | REMOVE | No meaningful semantic support found in text |

### 3.3 Threshold Justification

Thresholds were calibrated empirically against the two sample papers available prior to
full dataset processing. Cosine similarity scores in sentence embedding space do not
follow the same intuitive scale as percentage similarity — a score of 0.35 represents
strong topical alignment, not "35% similar". These values are stored as named constants
in the codebase and can be adjusted to recalibrate the framework.

### 3.4 Composite Quality Score

A single composite score per paper is computed as:
```
quality_score = accuracy_score − (error_count × 0.05) − (warning_count × 0.02)
quality_score = max(0, quality_score)
```

Where `accuracy_score` = proportion of CORRECT terms among all evaluated terms.
Consistency errors are penalized more than warnings because they represent actual
data problems rather than recommendations.

---

## 4. Key Findings

### 4.1 Accuracy Distribution

| Metric | Value |
|--------|-------|
| Mean accuracy score | 0.478 |
| Median accuracy score | 0.488 |
| Min accuracy score | 0.091 |
| Max accuracy score | 1.000 |
| Papers with accuracy ≥ 0.35 | 107 / 150 |
| Papers with accuracy < 0.20 | 11 / 150 |

The mean accuracy of **0.478** indicates that on average, less than half of
assigned terms have strong semantic support in the document text. This is a significant
finding: the catalog's taxonomy assignments are only partially aligned with actual content.

### 4.2 Term Recommendations Across Catalog

| Recommendation | Count | % of All Terms |
|----------------|-------|----------------|
| KEEP (score ≥ 0.35) | 1147 | 46.5% |
| REVIEW (score 0.20–0.34) | 883 | 35.8% |
| REMOVE (score < 0.20) | 436 | 17.7% |
| **Total** | **2466** | **100%** |

### 4.3 Most Frequently Suggested Missing Terms

The following concepts appeared most frequently as missing across the catalog,
suggesting systemic gaps in the taxonomy application:

| Rank | Suggested Term | Avg Relevance Score |
|------|---------------|---------------------|
| 1 | effects school cellphone | 0.8081 |
| 2 | extractive sector colombian | 0.7970 |
| 3 | fiscal perceptions transmission | 0.7807 |
| 4 | activos reciclables infraestructura | 0.7788 |
| 5 | effectiveness management training | 0.7762 |
| 6 | housing ecuador sexism | 0.7721 |
| 7 | resilience fragility banking | 0.7608 |
| 8 | adaptation guatemala crops | 0.7570 |
| 9 | mobile devices child | 0.7530 |
| 10 | caribbean trade flows | 0.7508 |

### 4.4 Papers Requiring Most Attention

The following papers have the lowest composite quality scores and should be
prioritized for manual metadata review:

| Title | Accuracy | Incorrect Terms | Errors | Quality Score |
|-------|----------|-----------------|--------|---------------|
| Combating Vaccine Hesitancy: The Case of HPV Vaccination | 0.091 | 7 | 0 | 0.091 |
| Globalization and Inequality in Latin America | 0.120 | 9 | 0 | 0.120 |
| External Crisis Vulnerability in Latin America and the Caribbean | 0.150 | 4 | 0 | 0.130 |
| Nudging the Trendsetters: Increasing Second-dose HPV Vaccination in Bo | 0.136 | 12 | 0 | 0.136 |
| How Accurately are Household Surveys Measuring the Size and Inequaliti | 0.150 | 8 | 0 | 0.150 |

### 4.5 Best Performing Papers

| Title | Accuracy | Quality Score |
|-------|----------|---------------|
| Capital Flow Management Measures and Dollarization | 1.000 | 1.000 |
| Fiscal Rules and Public Investment: The Case of Peru, 2000-2019 | 0.938 | 0.938 |
| Vieja infraestructura financia nueva infraestructura: Un modelo de cre | 0.917 | 0.897 |
| Addressing Regulatory Barriers to Trade in Services in  Latin America  | 0.917 | 0.867 |
| Following Public Finances: The Mirage of MDBs Countercyclicality | 0.875 | 0.855 |

---

## 5. Consistency Analysis

### 5.1 Flag Summary

| Severity | Count | Interpretation |
|----------|-------|----------------|
| ERROR | 10 | Must fix — missing required data or logical contradiction |
| WARNING | 50 | Should fix — missing recommended data or suspicious value |
| INFO | 28 | Nice to fix — minor formatting or style inconsistency |
| **Total** | **88** | |

### 5.2 Flags by Check Type

| Check | Flags | Description |
|-------|-------|-------------|
| missing_recommended_field | 46 | |
| keyword_format | 29 | |
| date_anomaly | 6 | |
| missing_required_field | 4 | |
| topic_count_anomaly | 2 | |
| page_count_anomaly | 1 | |

### 5.3 Key Consistency Findings

**Missing recommended fields (46 flags)** is the dominant issue.
Specifically: 20 papers have no keywords and 25 have no spatial coverage.
Both fields are critical for discoverability in a public-facing catalog.

**Keyword formatting (29 flags)** reveals a systemic inconsistency:
keywords are not standardized in terms of capitalization, length, or separator character.
This reduces the effectiveness of keyword-based search across the catalog.

**Date anomalies (6 flags)** were detected, including cases where publication dates
appear inconsistent with modification dates. These warrant manual verification.

**Missing required fields (4 flags)** include one paper with no title recorded,
which represents a critical gap in the catalog record.

---

## 6. Scalability Proposal

### 6.1 From 150 to 13,000+ Documents

The current pipeline is designed for reproducibility and transparency, but requires
optimization to scale to the full IDB catalog. The following architecture is proposed:

#### Phase 1 — Batch Processing (immediate, no infrastructure change)
- Process documents in batches of 500 using `SentenceTransformer.encode()` with `batch_size=32`
- Estimated processing time for 13,000 docs: ~2 hours on a standard CPU machine
- Store embeddings in a `.npy` file after first run to avoid recomputation
```python
# Efficient batch embedding with caching
import numpy as np
from pathlib import Path

cache_path = Path("data/cache/embeddings.npy")
if cache_path.exists():
    embeddings = np.load(cache_path)
else:
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)
    np.save(cache_path, embeddings)
```

#### Phase 2 — Vector Database (recommended for production)
Replace the in-memory cosine similarity computation with a vector database
(FAISS or ChromaDB). This enables:
- Sub-second similarity search across 13,000+ document embeddings
- Incremental updates (new documents without re-embedding the full catalog)
- Nearest-neighbor search for finding similar papers (bonus capability)
```
New document ingested
        ↓
Embed with MiniLM
        ↓
Insert into FAISS index
        ↓
Query: find taxonomy terms with cosine sim > 0.35
        ↓
Auto-assign matched terms + flag low-scoring existing terms
```

#### Phase 3 — Automated Metadata Enrichment Pipeline
For new publications entering the catalog:
```
Document ingested (PDF/text)
        ↓
Module 1: Extract and flatten metadata
        ↓
Module 2: Embed document + score existing terms
        ↓
Auto-assign: terms with score ≥ 0.35 confirmed
             terms with score 0.20–0.34 → human review queue
             terms with score < 0.20   → flagged for removal
        ↓
KeyBERT: suggest top-5 missing terms → human review queue
        ↓
Module 3: Consistency check → auto-flag errors
        ↓
Output: enriched metadata record + review queue items
```

### 6.2 Technology Stack for Production

| Component | Technology | Reason |
|-----------|-----------|--------|
| Embedding model | MiniLM (same) | Already multilingual, light, proven |
| Vector store | FAISS (CPU) or Pinecone (cloud) | Scales to millions of vectors |
| Orchestration | Apache Airflow or Prefect | Scheduled batch processing |
| Storage | PostgreSQL + S3 | Structured metadata + raw files |
| API layer | FastAPI | Expose enrichment as internal service |
| Monitoring | MLflow | Track model version and threshold drift |

### 6.3 Threshold Maintenance

Accuracy thresholds (currently 0.35 / 0.20) should be recalibrated periodically:
- After every 1,000 new documents processed
- When a new version of the taxonomy is released
- Recalibration method: human annotators label 50–100 term-paper pairs as
  correct/incorrect; thresholds are set to maximize F1 on that labeled set

---

## 7. Conclusions and Recommendations

### 7.1 Summary of Findings

1. **Semantic accuracy is moderate** (mean: 0.478). Nearly 1 in 5 assigned
   terms (436 total) lacks textual support and should be removed or replaced.

2. **Under-tagging is systemic**. The pipeline detected an average of 7.3 missing
   concepts per paper (1095 total suggestions). The catalog consistently
   fails to capture important concepts present in the document text.

3. **Structural quality is good but not uniform**. 91 of 150 papers are fully clean.
   The main structural issues are missing keywords/spatial coverage and inconsistent
   keyword formatting — both addressable through enforcement at ingestion time.

4. **59 papers (39.3%) score below 0.4** on the composite
   quality metric and should be prioritized for manual review.

### 7.2 Immediate Actions (Manual)

1. Review and update metadata for the 59 papers with quality score < 0.4
2. Add missing keywords to the 20 papers where this field is empty
3. Add spatial coverage to the 25 papers missing this field
4. Investigate the 4 papers with missing required fields (including the untitled paper)
5. Standardize keyword formatting: lowercase, semicolon-separated, max 40 characters

### 7.3 Process Improvements (Systematic)

1. **Enforce required fields at ingestion** — validate title, date, language, authors
   before a record is accepted into the catalog
2. **Implement automated scoring** for every new publication using this pipeline
3. **Set a minimum quality threshold** (suggested: 0.4) below which records enter
   a review queue before publication
4. **Standardize keyword guidelines** with a style guide for cataloguers

---

*Report generated programmatically by the IDB Metadata Quality Pipeline.*
*All findings are reproducible by re-running the pipeline from source data.*
