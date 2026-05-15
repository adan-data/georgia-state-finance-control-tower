# Contributing

Thanks for your interest in improving the Georgia DHS Finance Control Tower.

## Project goal

This repository is designed as a small internal analytics product that combines:

- verified DHS budget metrics,
- variance and trend analysis,
- scenario planning,
- fraud-risk scaffolding,
- and data quality / MLOps monitoring.

Contributions should improve correctness, clarity, reproducibility, or usability.

## How to contribute

1. Fork or clone the repository.
2. Create a branch for your work.
3. Make changes in small, reviewable commits.
4. Run the checks below before submitting a pull request.

## Local setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Build example models:

```bash
python -m src.build_models
```

Run tests:

```bash
pytest
```

Launch the dashboard:

```bash
streamlit run dashboard/app.py
```

## Contribution guidelines

- Keep functions small and readable.
- Prefer explicit, documented business logic over clever shortcuts.
- Update README or docs when behavior changes.
- If you change the metrics layer, explain the impact in `docs/data_pipeline.md`.
- If you change dashboard behavior, update `docs/dashboard_guide.md`.
- Do not commit secrets, credentials, or private data.
- Do not add real PII or production transaction records.

## Code style

- Use descriptive variable names.
- Add short docstrings for non-trivial functions.
- Preserve notebook numbering and sequencing.
- Keep dashboard language understandable to both technical and non-technical readers.

## Pull request checklist

Before opening a PR, confirm that:

- [ ] The pipeline runs without errors.
- [ ] `pytest` passes.
- [ ] The Streamlit app launches and all pages render.
- [ ] New docs are included if functionality changed.
- [ ] No generated local junk files are included in the commit.

## Suggested areas for improvement

- More formal forecasting models and backtesting.
- Better fraud-risk scoring on synthetic data.
- Stronger data lineage documentation.
- Expanded test coverage for transformation and validation logic.
- Exportable reports or scheduled pipeline automation.
