# System Architecture

This project is structured like a small internal analytics product for the Georgia Department of Human Services (DHS), rather than a one-off class assignment.

## High-Level Layers

- **Data ingestion & curation**  
  - `src/ingest_sources.py` records the official DHS annual-report URLs and the local filenames used in this repo.  
  - The curated annual metrics and division-level tables are stored in `data/processed/` and treated as the “source of truth” for all downstream analysis.

- **Metrics & business logic**  
  - `src/variance_analysis.py` computes budget vs actual, execution rates, efficiency ratios, and risk flags that power the Variance Analysis and executive brief.  
  - `src/budget_trends.py` computes year-over-year changes, Compound Annual Growth Rate (CAGR), rolling 3-year averages, and stress scenarios for the Budget Trends and Forecasting pages.

- **Fraud & anomaly scaffolding**  
  - `src/fraud_rules.py`, `src/fraud_anomaly.py`, and `src/fraud_case_queue.py` define simple rules and ranking for a synthetic transaction layer.  
  - These modules demonstrate how high-risk items would be identified and routed without touching real PII.

- **Validation & MLOps**  
  - `src/validate.py` generates schema, missingness, and duplicate reports for the verified metrics layer.  
  - `src/drift_monitor.py` and `notebooks/07_mlops_and_monitoring.ipynb` implement feature-drift checks and show how model monitoring slots into the control tower.  
  - `src/mlops_registry.py` sketches how model versions and statuses would be tracked.

- **Models**  
  - `src/build_models.py` trains and persists a linear budget trend model and an example fraud logistic model into `models/`, mirroring how production teams package models for reuse.

- **Presentation layer**  
  - `dashboard/app.py` is a multi-page Streamlit app (“Finance Control Tower”) with pages for Executive Summary, Variance, Trends, Forecasting + confidence band, Fraud & Risk, and Data Quality & MLOps.  
  - `docs/dashboard_guide.md` explains, page by page, what each part of the dashboard is for and how a DHS leader should read it.

- **Orchestration**  
  - `src/pipeline_runner.py` wires everything together so a single command can run ingestion, validation, metrics computation, and artifact export, similar to a nightly batch job in a real agency.

This architecture deliberately mirrors how a state agency or enterprise analytics team would separate concerns: curated data, business logic, models, quality checks, and a presentation layer on top.
