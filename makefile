# =============================================================================
# IDB Metadata Quality Assessment — Makefile
# =============================================================================
# USAGE:
#   make setup      → Create virtual environment and install dependencies
#   make run        → Run the full pipeline (all 5 modules in order)
#   make clean      → Delete all generated output files
#   make reset      → clean + re-run everything from scratch
#
# REQUIREMENTS:
#   uv must be installed. See README.md for installation instructions.
# =============================================================================

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
PYTHON     = uv run python
SRC        = src
OUTPUT     = data/output
REPORTS    = reports

# Source files in execution order
MODULE_1   = $(SRC)/001-read.py
MODULE_2   = $(SRC)/002-nlp.py
MODULE_3   = $(SRC)/003-check.py
MODULE_4   = $(SRC)/004-comparative.py
MODULE_5   = $(SRC)/005-report.py

# Output files — used by make to detect if a step needs to re-run
OUT_1      = $(OUTPUT)/01_papers_flat.csv
OUT_2      = $(OUTPUT)/02_term_scores.csv
OUT_3      = $(OUTPUT)/03_consistency_flags.csv
OUT_4      = $(OUTPUT)/04_comparative_dataset.csv
OUT_5      = $(REPORTS)/technical_report.md

# ---------------------------------------------------------------------------
# DEFAULT TARGET
# ---------------------------------------------------------------------------
.DEFAULT_GOAL := help

help:
	@echo ""
	@echo "  IDB Metadata Quality Assessment"
	@echo ""
	@echo "  Available commands:"
	@echo "    make setup    Create virtualenv and install dependencies"
	@echo "    make run      Run full pipeline (all 5 modules)"
	@echo "    make clean    Delete all generated output files"
	@echo "    make reset    clean + run everything from scratch"
	@echo ""

# ---------------------------------------------------------------------------
# SETUP
# Creates the virtual environment and installs all dependencies via uv.
# ---------------------------------------------------------------------------
setup:
	@echo "[setup] Creating virtual environment..."
	uv venv
	@echo "[setup] Installing dependencies..."
	uv pip install -r requirements.txt
	@echo "[setup] Done."

# ---------------------------------------------------------------------------
# PIPELINE STEPS
# Each step depends on the previous output file.
# Make will skip a step if its output is already newer than its source.
# This means re-running make after a partial failure resumes from
# the last successful step — it does not restart from scratch.
# ---------------------------------------------------------------------------

# Step 1: Load and flatten
$(OUT_1): $(MODULE_1) data/raw/working_papers_metadata.json data/raw/taxonomy_labels.json
	@echo "[1/5] Load and flatten..."
	$(PYTHON) $(MODULE_1)

# Step 2: NLP analysis (depends on step 1 output)
$(OUT_2): $(MODULE_2) $(OUT_1)
	@echo "[2/5] NLP analysis (this takes a few minutes)..."
	$(PYTHON) $(MODULE_2)

# Step 3: Consistency check (depends on step 1 output)
$(OUT_3): $(MODULE_3) $(OUT_1)
	@echo "[3/5] Consistency check..."
	$(PYTHON) $(MODULE_3)

# Step 4: Comparative dataset (depends on steps 2 and 3)
$(OUT_4): $(MODULE_4) $(OUT_2) $(OUT_3)
	@echo "[4/5] Building comparative dataset..."
	$(PYTHON) $(MODULE_4)

# Step 5: Technical report (depends on step 4)
$(OUT_5): $(MODULE_5) $(OUT_4)
	@echo "[5/5] Generating technical report..."
	$(PYTHON) $(MODULE_5)

# ---------------------------------------------------------------------------
# MAIN TARGETS
# ---------------------------------------------------------------------------

# Run the full pipeline
run: $(OUT_5)
	@echo ""
	@echo "Pipeline complete."
	@echo "  Main deliverable : $(OUT_4)"
	@echo "  Technical report : $(OUT_5)"
	@echo ""

# Delete all generated outputs (keeps raw data intact)
clean:
	@echo "[clean] Removing generated output files..."
	rm -f $(OUTPUT)/01_papers_flat.csv
	rm -f $(OUTPUT)/02_term_scores.csv
	rm -f $(OUTPUT)/02_suggested_terms.csv
	rm -f $(OUTPUT)/03_consistency_flags.csv
	rm -f $(OUTPUT)/03_consistency_summary.csv
	rm -f $(OUTPUT)/04_comparative_dataset.csv
	rm -f $(OUTPUT)/04_comparative_dataset_terms.csv
	rm -f $(REPORTS)/technical_report.md
	@echo "[clean] Done."

# Full reset: clean outputs and re-run everything
reset: clean run

# Declare targets that are not files
.PHONY: help setup run clean reset