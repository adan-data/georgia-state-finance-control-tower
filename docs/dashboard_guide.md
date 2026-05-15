# Dashboard Guide: Georgia DHS Finance Control Tower

This guide explains what each page of the Streamlit app is for and how a DHS leader or analyst should read it.

## Executive Summary

- **Audience:** DHS Commissioner, CFO, OPB analysts.
- **What it shows:**
  - Latest fiscal year, execution rate, and budget Compound Annual Growth Rate (CAGR) across 2019–2025.
  - A division spotlight for Division of Family & Children Services (DFCS), Division of Aging Services (DAS), and Safe Harbor for Sexually Exploited Children Fund Commission.
- **Why it matters:** Compresses the entire control tower into a single, screenshot-ready view with narrative bullets about concentration risk (DFCS), demographic investment (DAS), and the ramp-up of the Safe Harbor fund.

## Variance Analysis

- **Question:** Are we spending our budget effectively, and where are we systematically off?
- **What it shows:**
  - Budget vs. actuals per fiscal year.
  - Execution rates with a ±5% band around 100%.
  - Efficiency ratios (budget per employee, budget per person served) and simple risk flags.
  - A plain-language management brief generated from the same metrics.
- **Why it matters:** Highlights where DHS consistently over- or under-executes and where leadership should ask “why” (planning issues, operational constraints, or external shocks).

## Budget Trends

- **Question:** After smoothing out one-off spikes, is DHS funding trending up, flat, or down?
- **What it shows:**
  - Year-over-year changes in budget, actuals, and execution rate.
  - A rolling 3-year average line that takes each year and the two years before it, averaging them together to reveal the underlying trajectory.
- **Why it matters:** Long-horizon decisions (staffing, multi-year contracts, major programs) should follow the smoothed path, not every wiggle in annual appropriations.

## Forecasting Scenarios

- **Question:** What happens if we hold, grow, or cut the budget, and what does the historical trend itself suggest?
- **What it shows:**
  - Three simple policy paths: flat (0%), moderate growth (+5% per year), and austere cuts (−5% per year).
  - A linear-trend forecast fit to past DHS budgets, with an approximate 95% confidence band around the forecast.
- **Why it matters:**
  - Separates “what if we choose this path?” (scenario levers) from “what does history predict?” (trend forecast).
  - The shaded band makes uncertainty explicit: if a future budget lands outside the band, that is evidence of a deliberate policy shift or external shock, not just random fluctuation.

## Fraud and Risk

- **Question:** How would we operationalize fraud and anomaly detection on DHS payments?
- **What it shows:**
  - A synthetic transaction layer with flags for amount anomalies, round-dollar behavior, and weekend activity.
  - An auto-computed `model_score` that combines amount and flags into a 0–1 risk score.
  - The highest-risk tail (top N transactions) and a histogram of risk scores.
- **Why it matters:** Demonstrates how high-risk items would be ranked and queued for investigators and how a Machine Learning Operations (MLOps) loop would plug into the broader control tower once real labels are available.

## Data Quality and MLOps

- **Question:** Can we trust the numbers powering the dashboard, and are the models being monitored?
- **What it shows:**
  - Row counts, duplicate counts, and validation status for the verified metrics layer using `src/validate.py`.
  - Schema and missingness reports for each column.
  - A simple drift report for key transaction features, illustrating how stability metrics would surface distribution shifts over time.
- **Why it matters:** Moves data quality and model monitoring into the same interface as financial metrics, reinforcing that “trust in data” is part of the product, not an afterthought.

Together, these pages form a cohesive “Finance Control Tower” for Georgia DHS: top-line signals for executives, detailed variance and trend views for finance staff, and a scaffolding for fraud/MLOps and data quality that would scale into a production environment.
