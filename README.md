# IDB Working Papers — Metadata Quality Assessment

Technical assessment for the IDB Data Analyst position.  
Programmatic evaluation of metadata accuracy and consistency
for 150 IDB Working Papers, with a scalable enrichment proposal
for the full catalog of 13,000+ publications.

---

## Project Structure
```
bid_assessment/
│
├── data/
│   ├── raw/
│   │   ├── working_papers_metadata.json     ← Input: 150 papers (JSON-LD)
│   │   └── taxonomy_labels.json             ← Input: IDB taxonomy dictionary
│   └── output/
│       ├── 01_papers_flat.csv               ← Flattened papers with resolved IDs
│       ├── 02_term_scores.csv               ← Accuracy score per (paper, term)
│       ├── 02_suggested_terms.csv           ← Missing concepts per paper
│       ├── 03_consistency_flags.csv         ← One row per consistency flag
│       ├── 03_consistency_summary.csv       ← Flag counts per paper
│       ├── 04_comparative_dataset.csv       ← MAIN DELIVERABLE (paper-level)
│       └── 04_comparative_dataset_terms.csv ← Full term-level detail
│
├── src/
│   ├── 001-read.py        ← Module 1: Load, flatten, resolve IDs
│   ├── 002-nlp.py         ← Module 2: Semantic scoring + KeyBERT
│   ├── 003-check.py       ← Module 3: Structural validation
│   ├── 004-comparative.py ← Module 4: Assemble comparative dataset
│   └── 005-report.py      ← Module 5: Generate technical report
│
├── reports/
│   └── technical_report.md   ← Technical report (methodology + findings)
│
├── Makefile
├── requirements.txt
└── README.md
```

---

## Deliverables

| # | Deliverable | File |
|---|-------------|------|
| 1 | Code (clean, documented, reproducible) | `src/` |
| 2 | Comparative Metadata Dataset | `data/output/04_comparative_dataset.csv` |
| 3 | Technical Report | `reports/technical_report.md` |

---

## How to Run

### 1. Install uv (if not already installed)

**macOS / Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Create virtual environment and install dependencies
```bash
uv venv
uv pip install -r requirements.txt
```

> First run will download the NLP model (~120MB, cached afterwards).

### 3. Place input files
```
data/raw/working_papers_metadata.json
data/raw/taxonomy_labels.json
```

### 4. Run the pipeline

#### Option A — Run modules individually

**macOS / Linux:**
```bash
uv run src/001-read.py
uv run src/002-nlp.py
uv run src/003-check.py
uv run src/004-comparative.py
uv run src/005-report.py
```

**Windows:**
```powershell
uv run src\001-read.py
uv run src\002-nlp.py
uv run src\003-check.py
uv run src\004-comparative.py
uv run src\005-report.py
```

Each module reads from `data/output/` and writes back to `data/output/`.  
All modules print a diagnostic summary when complete.

#### Option B — Run everything with Make

If you have `make` installed, the entire pipeline runs in a single command:
```bash
make run
```

Additional make commands:

| Command | Description |
|---------|-------------|
| `make setup` | Create virtualenv and install dependencies |
| `make run` | Run full pipeline (all 5 modules in order) |
| `make clean` | Delete all generated output files |
| `make reset` | `clean` + `run` — full restart from scratch |

> **Smart resumption**: if the pipeline fails midway, running `make run` again
> skips steps whose outputs already exist and resumes from the failed step.
> Use `make reset` only when you want to rerun everything from scratch.

**Installing make on Windows** (required for Option B):
```powershell
# Option 1 — via winget
winget install GnuWin32.Make

# Option 2 — via chocolatey
choco install make
```

> **Note for Jupyter users**: replace `Path(__file__).resolve().parent.parent`
> with `Path.cwd()` in the path configuration block of each module.

---

## Methodology Summary

### What "accuracy" means here

A taxonomy term is **accurate** if cosine similarity between its sentence
embedding and the document embedding meets the threshold:

| Score | Verdict | Action |
|-------|---------|--------|
| ≥ 0.35 | CORRECT | Keep |
| 0.20 – 0.34 | MARGINAL | Review |
| < 0.20 | INCORRECT | Remove |

### Why sentence embeddings over TF-IDF

IDB documents mix English, Spanish, and Portuguese. TF-IDF is language-specific
and lexical — it cannot match "natural disaster" to a document discussing
"riesgo de desastres". The multilingual MiniLM model handles this correctly.

### Missing term detection

KeyBERT extracts the top-10 semantically central keyphrases per document.
Any keyphrase not covered by existing taxonomy terms is flagged as missing.

---

## Key Findings

- **Mean accuracy score: 0.478** — less than half of assigned terms have
  strong semantic support on average
- **436 terms flagged for removal** (18% of all assigned terms)
- **1,095 missing concepts detected** across the catalog (~7.3 per paper)
- **59 papers score below 0.4** on the composite quality metric
- **46 missing recommended fields** — mainly keywords and spatial coverage
- **29 keyword formatting inconsistencies** — systemic, addressable at ingestion

---

## Scalability

The pipeline is designed to scale to 13,000+ documents through:

1. **Embedding caching** — compute once, reuse across runs
2. **Vector database** (FAISS/ChromaDB) — sub-second similarity search at scale
3. **Automated ingestion pipeline** — score and flag every new document on arrival
4. **Human review queue** — only MARGINAL terms require human attention;
   CORRECT and INCORRECT are handled automatically

See Section 6 of the technical report for the full architecture proposal.