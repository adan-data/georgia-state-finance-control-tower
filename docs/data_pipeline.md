# Data Pipeline: From DHS Reports to Verified Metrics

This document explains how raw public information is turned into the `data/processed` layer that powers the dashboard and notebooks.

## 1. Sources

The project uses publicly available information from the Georgia Department of Human Services (DHS):

- DHS annual reports / budget documents for state fiscal years 2019–2025 (approvals and appropriations).
- Division-level budget tables from DHS reports for SFY 2023–2025 (e.g., Division of Family & Children Services (DFCS), Division of Aging Services (DAS), Safe Harbor for Sexually Exploited Children Fund Commission).
- A synthetic transaction dataset generated via `src/synthetic_transactions.py` to demonstrate fraud and MLOps workflows without touching real PII or production systems.

The official URLs for these reports are recorded in `src/ingest_sources.py` so they can be re-downloaded or re-extracted if DHS updates their website structure.

## 2. Extraction

Because the primary sources are PDFs and reports, table extraction is a mix of scripted and manual steps:

1. **Download**  
   - DHS annual reports are downloaded and stored locally (not committed to the repo to keep size and licensing manageable).

2. **Table extraction**  
   - Appropriation and division tables are extracted using a combination of PDF table tools (e.g., tabula/camelot) and manual verification.
   - For each table, key fields are retained:
     - Fiscal year
     - Division / program name
     - Appropriated amount in USD

3. **Normalization**  
   - Column names are standardized to snake_case, such as `fiscal_year`, `division`, `amount_millions`, `budget_billion_usd`.
   - Fiscal years are converted to numeric types.
   - Amounts are converted to consistent units:
     - Billions of USD for the annual DHS metrics table.
     - Millions of USD for division-level tables.

The resulting curated files are stored in `data/processed/`:

- `dhs_verified_annual_metrics.csv` – one row per fiscal year (2019–2025) with DHS-wide budget, actuals, execution rate, and efficiency ratios.
- `dhs_division_budget_2023_2025.csv` – one row per division per year (2023–2025) with amount in millions and percentage of DHS total.

These are the only datasets the dashboard reads directly.

## 3. Exploration and Cleaning

Exploration and cleaning decisions are documented in the numbered notebooks:

- `notebooks/01_data_inventory_and_eda.ipynb` – column profiling, dtype checks, basic distributions, and identification of obvious issues such as outliers or inconsistent labels.
- `notebooks/02_validation_checks.ipynb` – end-to-end validation of schema and simple business rules (e.g., non-negative amounts, unique fiscal years in the annual metrics layer).
- `notebooks/04_reconciliation_and_exception_log.ipynb` – reconciliation of totals back to the published DHS figures and logging of any exceptions or adjustments.

These notebooks function as a reproducible “lab book” of the data decisions made before committing to the `data/processed` layer.

## 4. Programmatic Validation

The same checks are automated in code so they can run in a pipeline, not just in notebooks:

- `src/validate.py` produces:
  - `schema_report.csv` – expected vs. observed dtypes, unique counts, and ranges per column.
  - `missingness_report.csv` – count and percent of missing values per column.
  - `duplicate_report.csv` – number of duplicate rows and a pass/warn/fail decision.
  - `final_validation_summary()` – a single-row summary of row count, issues, and overall status that is displayed in the “Data Quality and MLOps” dashboard page.

Running `src/pipeline_runner.py` executes these checks and writes the reports into `data_quality/` and `artifacts/` so that they are captured alongside the analytics outputs.

## 5. Why only processed data is versioned

Raw PDFs and agency originals are:

- Large, binary, and sometimes subject to different retention rules.
- Stable enough that the important variation is at the curated metrics level rather than in the PDFs themselves.

To keep the repository focused and manageable, this project:

- Documents the official DHS sources in `src/ingest_sources.py` and in the README.
- Commits the cleaned, validated `data/processed` tables with enough detail to trace metrics back to their divisional and annual origins.
- Uses notebooks 01–04 as the primary record of EDA, cleaning, and reconciliation decisions.

This separation mirrors how an internal analytics team would treat source systems (agency PDFs), curated data (this repository), and downstream products (dashboards, reports).
