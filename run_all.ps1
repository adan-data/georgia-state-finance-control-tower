# run_all.ps1 - Georgia DHS Finance Control Tower
# Full pipeline: data generation, validation, outputs, dashboard launch

Write-Host ""
Write-Host "=== Georgia DHS Finance Control Tower ===" -ForegroundColor Cyan
Write-Host "Starting full pipeline run..." -ForegroundColor White
Write-Host ""

# Step 1: Generate synthetic data
Write-Host "[1/5] Generating synthetic department budget and transaction data..." -ForegroundColor Yellow
python -c "
import pandas as pd, numpy as np
from pathlib import Path
np.random.seed(42)
departments = ['DFCS','DAS','Safe Harbor','Office of Family Independence','Child Support Services']
years = list(range(2019,2026))
n = 4000
dept_list = np.random.choice(departments, n, p=[0.40,0.20,0.05,0.20,0.15])
vendor_pool = [('VND-' + str(i).zfill(3)) for i in range(1,41)]
vw = np.array([8,7,6,5,5]+[1]*35, dtype=float); vw /= vw.sum()
vendor_ids = np.random.choice(vendor_pool, n, p=vw)
amounts = np.concatenate([np.random.lognormal(8,1.2,int(n*0.92)), np.random.choice([499.99,999.99,4999.99,9999.99,24999.99],int(n*0.08))])
np.random.shuffle(amounts); amounts = amounts[:n]
hour_p = np.array([0.01]*6+[0.08,0.08,0.08]+[0.12]*6+[0.07]*6+[0.02,0.02,0.02], dtype=float); hour_p /= hour_p.sum()
hours = np.random.choice(range(24), n, p=hour_p)
weekdays = np.random.choice(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'], n, p=[0.22,0.22,0.22,0.22,0.10,0.01,0.01])
flag_round = (amounts % 1000 < 1).astype(int)
flag_weekend = pd.Series(weekdays).isin(['Sat','Sun']).astype(int).values
flag_offhours = ((hours < 7) | (hours > 19)).astype(int)
flag_threshold = (((amounts % 500) > 490) | ((amounts % 1000) > 990)).astype(int)
flag_split = np.zeros(n, dtype=int)
for i in range(1,n):
    if vendor_ids[i]==vendor_ids[i-1] and abs(amounts[i]-amounts[i-1])<50 and amounts[i]<5000:
        flag_split[i]=1
model_score = (0.25*(amounts/amounts.max())+0.20*flag_round+0.15*flag_weekend+0.20*flag_offhours+0.15*flag_threshold+0.05*flag_split).clip(0,1)
df = pd.DataFrame({
    'transaction_id': [('TXN-' + str(i).zfill(5)) for i in range(1,n+1)],
    'fiscal_year': np.random.choice(years,n),
    'department': dept_list,
    'vendor_id': vendor_ids,
    'amount': amounts.round(2),
    'hour_submitted': hours,
    'day_of_week': weekdays,
    'flag_round_dollar': flag_round,
    'flag_weekend': flag_weekend,
    'flag_off_hours': flag_offhours,
    'flag_threshold_proximity': flag_threshold,
    'flag_split_transaction': flag_split,
    'model_score': model_score.round(4),
    'risk_tier': pd.cut(model_score,bins=[0,0.33,0.66,1.0],labels=['Low','Medium','High']).astype(str)
})
Path('data/processed').mkdir(parents=True, exist_ok=True)
df.to_csv('data/processed/synthetic_dhs_transactions.csv', index=False)
dept_budget_shares = {'DFCS':0.52,'DAS':0.22,'Safe Harbor':0.02,'Office of Family Independence':0.14,'Child Support Services':0.10}
total_budgets = {2019:3.21,2020:3.38,2021:3.55,2022:3.72,2023:3.95,2024:4.18,2025:4.42}
rows=[]
for yr in range(2019,2026):
    for dept,share in dept_budget_shares.items():
        budget=round(total_budgets[yr]*share,3)
        noise={'DFCS':(0.97,1.01),'DAS':(0.96,1.00),'Safe Harbor':(0.85,1.10),'Office of Family Independence':(0.95,1.02),'Child Support Services':(0.93,1.00)}
        lo,hi=noise[dept]; actual=round(budget*np.random.uniform(lo,hi),3)
        rows.append({'fiscal_year':yr,'department':dept,'budget_billion_usd':budget,'actual_billion_usd':actual,'execution_rate':round((actual/budget)*100,2),'variance_pct':round((actual-budget)/budget*100,2)})
ddf = pd.DataFrame(rows)
ddf['yoy_budget_change_pct'] = (ddf.groupby('department')['budget_billion_usd'].pct_change()*100).round(2)
ddf.to_csv('data/processed/synthetic_dept_budget.csv', index=False)
print('  Synthetic data generated successfully.')
"

# Step 2: Run validation
Write-Host ""
Write-Host "[2/5] Running validation checks..." -ForegroundColor Yellow
python -c "
from pathlib import Path
import pandas as pd
p = Path('data/processed/dhs_verified_annual_metrics.csv')
if p.exists():
    from src.validate import final_validation_summary, missingness_report, duplicate_report
    df = pd.read_csv(p)
    summary = final_validation_summary(df)
    Path('data_quality').mkdir(exist_ok=True)
    summary.to_csv('data_quality/validation_summary.csv', index=False)
    missingness_report(df).to_csv('data_quality/missingness_report.csv', index=False)
    duplicate_report(df).to_csv('data_quality/duplicate_report.csv', index=False)
    print('  Validation complete. Status: ' + str(summary['status'].iloc[0]))
else:
    print('  WARNING: dhs_verified_annual_metrics.csv not found - skipping validation.')
"

# Step 3: Run pipeline runner if present
Write-Host ""
Write-Host "[3/5] Running pipeline runner..." -ForegroundColor Yellow
if (Test-Path "src/pipeline_runner.py") {
    python src/pipeline_runner.py
    Write-Host "  Pipeline runner complete." -ForegroundColor Green
} else {
    Write-Host "  src/pipeline_runner.py not found - skipping." -ForegroundColor Gray
}

# Step 4: Confirm key output files
Write-Host ""
Write-Host "[4/5] Checking output files..." -ForegroundColor Yellow
$files = @(
    "data/processed/dhs_verified_annual_metrics.csv",
    "data/processed/synthetic_dhs_transactions.csv",
    "data/processed/synthetic_dept_budget.csv",
    "data_quality/validation_summary.csv"
)
foreach ($f in $files) {
    if (Test-Path $f) {
        Write-Host "  [OK]      $f" -ForegroundColor Green
    } else {
        Write-Host "  [MISSING] $f" -ForegroundColor Red
    }
}

# Step 5: Launch Streamlit dashboard
Write-Host ""
Write-Host "[5/5] Launching Streamlit dashboard..." -ForegroundColor Yellow
Write-Host "  Open http://localhost:8501 in your browser." -ForegroundColor Cyan
Write-Host ""
streamlit run dashboard/app.py
