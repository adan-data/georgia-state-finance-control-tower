# Georgia State Finance Control Tower

> A public-sector analytics project built to help agency leaders identify budget risk early, improve control monitoring, and prioritize management action - built on verified Georgia DHS public data with a clearly separated synthetic fraud-prototype layer.

---

## Why This Project Matters

Most government finance analytics projects fall into one of two failure modes: they either use fabricated data that looks clean but means nothing, or they pull real data without any governance layer and produce outputs no one can trust. This project avoids both.

The Georgia DHS Finance Control Tower is anchored in verified, publicly available Georgia Department of Human Services annual report data (FY2019–FY2025). Every budget figure, execution rate, and trend calculation traces back to an official source. The fraud, spending intelligence, and risk monitoring layers are built on clearly labeled synthetic transaction data - realistic enough to demonstrate a full investigative workflow, honest enough to never be mistaken for real case findings.

Georgia DHS manages more than $4.4B in annual appropriations across human services programs. Without a structured monitoring layer, finance staff face three chronic problems:

1. Budget risk goes undetected until it is expensive.
2. Forecasts are built manually and inconsistently.
3. Fraud review is reactive, not prioritized.

This project builds the analytical infrastructure to address all three.

---

## Key Results - Verified Finance Layer

These findings come directly from the verified Georgia DHS annual report data (FY2019–FY2025):

- Budget grew from **$3.21B in FY2019 to $4.42B in FY2025**, a **37.7% increase** over the period.
- The compound annual growth rate (CAGR) was **5.48%**, indicating consistent multi-year growth pressure.
- Execution rate stayed between **97% and 102%** every year - zero years fell below the 95% watch threshold.
- No year exceeded budget by more than 2%, which suggests stable fiscal controls and disciplined appropriation use.
- The linear trend model outperforms the naive baseline forecast (MAE 0.117 vs 0.380), supporting its use for FY2026–FY2028 planning.
- FY2026–FY2028 planning scenarios range from **$3.76B (austere -5%/yr)** to **$5.07B (moderate +5%/yr)**, giving leadership a clear view of how policy choices compound over three years.

---

## Key Results - Synthetic Transaction and Spending Intelligence Layer

These findings come from the synthetic transaction and department budget data. They are illustrative, not real case findings, but the methodology mirrors real government finance investigative workflows.

### Vendor concentration risk
- The synthetic portfolio shows **high vendor concentration**: the top 3 vendors account for a disproportionate share of total payments across all departments.
- In a real portfolio, this pattern would trigger a vendor risk review - concentration this high means that a single vendor relationship failure, billing error, or fraud incident would have outsized impact on operations.
- The top 10 vendors are ranked by payment share to give investigators a clear starting point.

### Split transaction detection
- The analysis flagged **clusters of transactions submitted by the same vendor with amounts just below approval thresholds** - a textbook fraud pattern known as "structuring" or threshold-proximity abuse.
- These are not random - they appear across multiple synthetic department-vendor pairs, which would suggest coordinated behavior in a real portfolio.
- In practice, these clusters would be routed to an investigator queue for manual review and vendor inquiry.

### Off-hours and weekend submission anomalies
- Submission timing varies meaningfully by department. Some synthetic departments show elevated off-hours and weekend submission rates.
- High off-hours rates are a control gap signal: they may indicate transactions being pushed through outside normal approval windows, which bypasses oversight and increases fraud exposure.
- In a real environment, these patterns would prompt a review of approval workflow controls and system access policies for the flagged departments.

### Department-level execution risk
- The department execution heatmap shows that **Safe Harbor** carries the most volatile execution profile, with rates ranging from below 90% to above 105% across fiscal years - reflecting the program's ramp-up from symbolic to operational funding.
- **Child Support Services** shows the most consistent under-execution pattern, which in a real setting would prompt a review of whether appropriations are calibrated to actual program capacity.
- Departments with year-over-year budget spikes above 15% are flagged automatically, giving budget analysts a prioritized list for management explanation requests.

### Department-to-vendor flow mapping
- The top 25 department-vendor payment pairs are surfaced for review. Unexpected pairings - departments routing payments to vendors outside their normal scope - are a starting point for deeper investigation.
- This flow view mirrors the kind of spending network analysis used by government inspectors general and internal audit teams.

### Fraud risk scoring
- 4,000 synthetic transactions are scored using a layered approach: rule-based flags first, then anomaly detection, then a logistic regression risk model.
- Transactions are ranked into **High / Medium / Low** review tiers. The high-risk tail is the investigator queue.
- The architecture - rules → anomaly flags → ML score → ranked queue - is the same pattern used in real public sector fraud monitoring systems. The point is not the AUC on synthetic data; it is demonstrating that the workflow is production-ready.

---

## How to Run the Dashboard

1. Install the required packages.
2. Run `run_all.ps1` for the full automated workflow.
3. The dashboard launches automatically at the end.

```powershell
.\run_all.ps1
```

If you prefer to run manually:

```bash
pip install streamlit pandas numpy scikit-learn plotly seaborn matplotlib
streamlit run app.py
```

---

## What's Included

- `app.py` - Streamlit dashboard (Executive Summary, Variance Analysis, Budget Trends, Forecasting Scenarios, Fraud and Risk, Spending Intelligence, Data Quality / MLOps).
- `run_all.ps1` - One-step Windows automation script for the full project workflow.
- `src/dept_risk.py` - Department-level risk module: execution heatmap, vendor concentration, split detection, spend velocity.
- `src/` - All other analysis modules: validation, variance, trends, forecasting, fraud logic, and drift monitoring.
- `notebooks/` - Nine analytical notebooks from EDA through MLOps.
- `data/processed/` - Verified annual metrics, synthetic transactions, and synthetic department budget data.
- `data_quality/` - Validation and quality-control outputs.
- `docs/` - Supporting documentation.
- `figures/` - Saved visual outputs.
- `models/` - Saved model artifacts and registry outputs.
- `tests/` - Project logic checks and tests.
- `logs/` - Run and process logs.
- `requirements.txt` - Python dependencies.
- `.gitignore` - Files and folders excluded from version control.

---

## Recommended Workflow

1. Run `run_all.ps1` to generate or refresh all outputs.
2. Review the notebooks in order (01 → 09) for the full analytical narrative.
3. Launch the dashboard with Streamlit.
4. Use the Executive Summary as the landing page, then explore the supporting pages.

---

## What It Does - Layer by Layer

### Layer 1 · Verified Finance Data (`data/processed/`)
- `dhs_verified_annual_metrics.csv` - FY2019–FY2025 budget, actuals, employees, served population, execution rate, budget per employee, and budget per person served.
- `dhs_budget_comparison_seed.csv` - reconciliation seed for budget-to-actual matching.

### Layer 2 · Variance Analysis (`src/variance_analysis.py`)
Computes budget-to-actual variance, execution rate, YoY absolute and percentage change, efficiency ratios, and risk flags. Generates a plain-language management brief automatically from live data - no hard-coded text.

### Layer 3 · Budget Trends (`src/budget_trends.py`)
Calculates CAGR, trend direction, rolling 3-year average, and three planning scenarios: flat, moderate +5%, and austere -5%. All outputs are generated from the verified data layer.

### Layer 4 · Forecasting Models (`src/budget_forecast_models.py`)
Three models - baseline, linear trend, and ridge regression - compared on held-out data. The linear trend model outperforms the naive baseline and projects FY2026–FY2028 planning values.

### Layer 5 · Fraud and Risk Monitoring (`src/fraud_risk_models.py`, `src/fraud_rules.py`, `src/fraud_anomaly.py`, `src/fraud_case_queue.py`)
4,000 synthetic transactions scored using rule-based flags (round-dollar amounts, weekend submissions, just-below-threshold patterns), anomaly detection, and logistic regression. Transactions ranked into High / Medium / Low review tiers.

### Layer 6 · Spending Intelligence (`src/dept_risk.py`)
Department-level budget execution heatmap, YoY spike detection, vendor concentration analysis, department-to-vendor flow mapping, split transaction detection, and off-hours spend velocity. Mirrors real investigative workflows used in government finance auditing and inspector general reviews.

**Synthetic data note:** The department and vendor data is clearly labeled as synthetic. The methodology - concentration thresholds, split detection logic, timing anomaly flags - reflects real patterns used by government finance analysts and auditors.

### Layer 7 · Data Validation (`src/validate.py`)
Schema check, missingness report, duplicate detection, and pass/warn/fail validation summary. The verified layer passed all checks: zero missing values, zero duplicates, clean schema.

### Layer 8 · MLOps and Drift Monitoring (`src/drift_monitor.py`, `src/mlops_registry.py`)
Population Stability Index (PSI) monitors whether the transaction distribution has drifted from the training baseline. Current PSI = 0.010 - well below the 0.10 warning threshold. The model registry tracks model name, version, AUC, and registration timestamp.

### Layer 9 · Streamlit Dashboard (`app.py`)
Seven pages: Executive Summary, Variance Analysis, Budget Trends, Forecasting Scenarios, Fraud and Risk, Spending Intelligence, Data Quality and MLOps. Every metric is computed from pipeline outputs - no hard-coded placeholder values.

### Layer 10 · Nine Notebooks (`notebooks/`)

| Notebook | Business Question |
|---|---|
| 01 Data Inventory and EDA | Is the source data ready to support decisions? |
| 02 Validation Checks | What validation issues could weaken trust? |
| 03 Budget to Actual Variance | Where is spending diverging from plan? |
| 04 Reconciliation and Exception Log | Which records don't match and why? |
| 05 Risk Flags and Management Brief | What should leadership act on now? |
| 06 Fraud Risk Monitoring | Which transactions need priority review? |
| 07 MLOps and Monitoring | Is the model still performing as expected? |
| 08 Budget Forecasting Models | What are the likely resource levels for the next 3 years? |
| 09 Fraud Risk Modelling | Can we rank transactions by risk to guide analyst effort? |

---

## Role Alignment

| Skill | Where demonstrated |
|---|---|
| Budget analysis and execution monitoring | Variance module, notebook 03, Executive Summary |
| Financial trend analysis and forecasting | Budget trends module, forecasting models, notebook 08 |
| Risk identification and escalation | Risk flags module, management brief, notebook 05 |
| Fraud review prioritization | Fraud pipeline, case queue, notebooks 06 and 09 |
| Spending and vendor risk analysis | Spending Intelligence page, dept_risk module |
| Data quality and governance | Validation module, MLOps layer, notebooks 02 and 07 |
| Plain-language management reporting | Auto-generated brief, dashboard narrative throughout |
| Public sector data literacy | Verified DHS annual report data; honest scope limits stated throughout |

---

## Technical Stack

- Python 3.12 - pandas, numpy, scikit-learn, statsmodels.
- Streamlit - interactive dashboard.
- Plotly - interactive charts.
- Seaborn / Matplotlib - polished executive visuals.
- Jupyter - analytical notebooks.

---

## Project Limitations

The verified data layer covers annual summary totals only. It does not yet include:

- Monthly actuals or expenditure detail.
- Vendor-level transaction records from official sources.
- Division-level budget breakdowns from official sources.

The department spending and vendor analysis layers use clearly labeled synthetic data. These limitations are acknowledged throughout the project - in notebooks, in the dashboard, and in the management brief.

---

## License / Data Note

The verified DHS finance layer is based on publicly available Georgia DHS annual report data. The fraud, spending intelligence, and risk monitoring layers use clearly labeled synthetic transaction and department data. Synthetic data is intentionally separate from the verified finance layer and does not represent real DHS transactions, vendors, departments, or case findings. It exists solely to demonstrate the analytical workflow.

---

## Project Structure

```text
georgia-state-finance-control-tower/
├── dashboard/
├── data/
│   └── processed/
│       ├── dhs_verified_annual_metrics.csv
│       ├── dhs_budget_comparison_seed.csv
│       ├── synthetic_dhs_transactions.csv
│       └── synthetic_dept_budget.csv
├── data_quality/
├── docs/
├── figures/
├── logs/
├── models/
├── notebooks/
├── src/
│   ├── dept_risk.py
│   ├── validate.py
│   ├── variance_analysis.py
│   ├── budget_trends.py
│   ├── budget_forecast_models.py
│   ├── fraud_rules.py
│   ├── fraud_anomaly.py
│   ├── fraud_case_queue.py
│   ├── fraud_risk_models.py
│   ├── drift_monitor.py
│   └── mlops_registry.py
├── tests/
├── .gitignore
├── CONTRIBUTING.md
├── README.md
├── requirements.txt
└── run_all.ps1
```
