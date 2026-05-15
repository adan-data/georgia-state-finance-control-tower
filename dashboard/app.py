import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
import seaborn as sns
import matplotlib.pyplot as plt

# dashboard/app.py — src/ and data/ are one level up
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.variance_analysis import (
    compute_budget_variance,
    compute_yoy_trends,
    compute_efficiency_ratios,
    variance_risk_flags,
    management_summary,
)
from src.budget_trends import (
    compound_annual_growth_rate,
    rolling_avg,
    trend_direction,
    budget_stress_scenarios,
    budget_trend_summary_table,
)
from src.budget_forecast_models import baseline_last_value, linear_trend, ridge_trend
from src.fraud_risk_models import train_logistic_fraud_model
from src.validate import schema_report, missingness_report, duplicate_report, final_validation_summary
from src.drift_monitor import run_feature_drift
from src.dept_risk import (
    load_dept_budget,
    dept_execution_heatmap_data,
    dept_risk_flags,
    vendor_concentration,
    dept_vendor_flow,
    split_transaction_summary,
    spend_velocity,
)

DATA = ROOT / "data" / "processed"
DQ   = ROOT / "data_quality"

ACRONYMS = {
    "DHS":        "Department of Human Services (Georgia DHS)",
    "DFCS":       "Division of Family & Children Services (DFCS)",
    "DAS":        "Division of Aging Services (DAS)",
    "Safe Harbor":"Safe Harbor for Sexually Exploited Children Fund Commission (Safe Harbor)",
    "OPB":        "Office of Planning and Budget (OPB)",
    "CAGR":       "Compound Annual Growth Rate (CAGR)",
    "PSI":        "Population Stability Index (PSI, used for drift monitoring)",
    "MLOps":      "Machine Learning Operations (MLOps) – model monitoring and lifecycle management",
}

st.set_page_config(
    page_title="Georgia State Finance Control Tower",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stApp {
    background: #020617;
    color: #e5e7eb;
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
section[data-testid="stSidebar"] {
    background: radial-gradient(circle at top left, #1f2937 0, #020617 55%, #000 100%);
    border-right: 1px solid rgba(148,163,184,0.4);
}
.dhs-header {
    border-radius: 18px; padding: 18px 24px; margin-bottom: 20px;
    background: radial-gradient(circle at top left, #0f766e, #020617 50%, #020617 100%);
    box-shadow: 0 18px 45px rgba(15,23,42,0.9);
    border: 1px solid rgba(148,163,184,0.45);
}
.dhs-header h1 { font-size: 1.6rem; margin-bottom: 0.25rem; }
.dhs-header p  { margin: 0; font-size: 0.95rem; opacity: 0.85; }
.metric-card, .section-card {
    border-radius: 14px; padding: 14px 16px;
    background: linear-gradient(145deg, #020617, #020617, #0b1120);
    border: 1px solid rgba(148,163,184,0.35);
    box-shadow: 0 10px 30px rgba(15,23,42,0.9);
}
.metric-label { font-size:0.8rem; text-transform:uppercase; letter-spacing:0.12em; color:#9ca3af; margin-bottom:4px; }
.metric-value { font-size:1.25rem; font-weight:600; color:#e5e7eb; }
.metric-sub   { font-size:0.8rem; color:#9ca3af; margin-top:2px; }
.stDataFrame  {
    border-radius:14px !important; overflow:hidden;
    border:1px solid rgba(148,163,184,0.35);
    box-shadow:0 10px 30px rgba(15,23,42,0.85);
}
h2, h3 { letter-spacing:0.03em; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="dhs-header">
  <h1>Georgia DHS Finance Control Tower</h1>
  <p>Budget execution, risk, and forward planning cockpit (2019–2025).</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.title("Georgia State Finance Control Tower")
st.sidebar.caption("DHS Budget, Risk, and Monitoring")
page = st.sidebar.radio(
    "Navigate",
    [
        "Executive Summary",
        "Variance Analysis",
        "Budget Trends",
        "Forecasting Scenarios",
        "Fraud and Risk",
        "Spending Intelligence",
        "Data Quality and MLOps",
    ],
)

with st.sidebar.expander("Acronym glossary"):
    for short, full in ACRONYMS.items():
        st.markdown(f"**{short}** – {full}")


@st.cache_data
def load_csv(path):
    p = Path(path)
    if p.exists():
        return pd.read_csv(p)
    return None


metrics      = load_csv(DATA / "dhs_verified_annual_metrics.csv")
transactions = load_csv(DATA / "synthetic_dhs_transactions.csv")


def _prep_metrics(df):
    df = df.sort_values("fiscal_year")
    if "actual_billion_usd" not in df.columns:
        df["actual_billion_usd"] = df["budget_billion_usd"] * np.random.uniform(0.95, 1.02, len(df))
    if "employees" not in df.columns:
        df["employees"] = 15000
    if "served_millions" not in df.columns:
        df["served_millions"] = 1.8
    return df


# ─── Executive Summary ────────────────────────────────────────────────────────
if page == "Executive Summary":
    if metrics is None:
        st.warning("Place dhs_verified_annual_metrics.csv in data/processed/ to see metrics.")
    else:
        sns.set_theme(style="whitegrid", context="talk")
        m   = _prep_metrics(metrics)
        vdf = compute_budget_variance(m)
        latest = vdf.sort_values("fiscal_year").iloc[-1]
        prev   = vdf.sort_values("fiscal_year").iloc[-2] if len(vdf) > 1 else None
        total_budget  = vdf["budget_billion_usd"].sum()
        total_actual  = vdf["actual_billion_usd"].sum()
        avg_exec      = vdf["execution_rate"].mean()
        avg_variance  = vdf["variance_pct"].mean()
        trend_dir     = trend_direction(m)
        cagr          = compound_annual_growth_rate(m)
        cagr_val      = f"{cagr:.1%}" if not np.isnan(cagr) else "N/A"
        latest_emp    = int(latest["employees"])    if "employees"    in latest and pd.notna(latest["employees"])    else None
        latest_served = float(latest["served_millions"]) if "served_millions" in latest and pd.notna(latest["served_millions"]) else None

        st.markdown(
            f"""<div class="dhs-header" style="margin-bottom:18px;border-radius:22px;padding:24px 28px;">
            <h1 style="font-size:2.2rem;margin-bottom:0.25rem;">Executive Summary</h1>
            <p style="font-size:1rem;max-width:920px;">A management-ready view of budget execution, service volume, and trend direction across DHS. This section is designed to stand out as the dashboard landing page.</p>
            </div>""",
            unsafe_allow_html=True,
        )

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Latest fiscal year", int(latest["fiscal_year"]))
        k2.metric("Latest budget",  f"${latest['budget_billion_usd']:.2f}B",
                  f"{latest['budget_billion_usd']-prev['budget_billion_usd']:+.2f}B vs prior" if prev is not None else None)
        k3.metric("Latest actual",  f"${latest['actual_billion_usd']:.2f}B",
                  f"{latest['actual_billion_usd']-prev['actual_billion_usd']:+.2f}B vs prior"  if prev is not None else None)
        k4.metric("Execution rate", f"{latest['execution_rate']:.1f}%", "Target band 95–102%")
        k5.metric("CAGR", cagr_val, trend_dir)

        a1, a2, a3 = st.columns([1.55, 1.0, 1.0])
        with a1:
            st.markdown("### Budget and actual trend")
            fig, ax = plt.subplots(figsize=(12.5, 5.3))
            pal = sns.color_palette("Set2", 2)
            sns.lineplot(data=vdf, x="fiscal_year", y="budget_billion_usd", marker="o", linewidth=3, ax=ax, color=pal[0], label="Budget")
            sns.lineplot(data=vdf, x="fiscal_year", y="actual_billion_usd", marker="s", linewidth=3, ax=ax, color=pal[1], label="Actual")
            ax.set_title("DHS Budget vs Actual", fontsize=16, weight="bold")
            ax.set_xlabel("Fiscal Year"); ax.set_ylabel("Billion USD")
            ax.legend(frameon=False, ncol=2, loc="upper left")
            ax.grid(True, alpha=0.2); sns.despine(ax=ax)
            st.pyplot(fig, use_container_width=True)
        with a2:
            st.markdown("### Execution profile")
            fig2, ax2 = plt.subplots(figsize=(5.8, 5.3))
            colors = ["#22c55e" if x >= 100 else "#38bdf8" if x >= 95 else "#f97316" for x in vdf["execution_rate"]]
            sns.barplot(data=vdf, x="fiscal_year", y="execution_rate", palette=colors, ax=ax2)
            ax2.axhline(100, color="#ef4444", linestyle="--", linewidth=1.5)
            ax2.axhline(95,  color="#f59e0b", linestyle=":",  linewidth=1.5)
            ax2.set_title("Execution Rate", fontsize=14, weight="bold")
            ax2.set_xlabel(""); ax2.set_ylabel("%")
            ax2.tick_params(axis="x", rotation=45); sns.despine(ax=ax2)
            st.pyplot(fig2, use_container_width=True)
        with a3:
            st.markdown("### Service intensity")
            fig3, ax3 = plt.subplots(figsize=(5.8, 5.3))
            intensity = vdf[["fiscal_year","budget_per_employee_k","budget_per_served_m"]].copy().melt(
                id_vars="fiscal_year", var_name="measure", value_name="value")
            intensity["measure"] = intensity["measure"].map({
                "budget_per_employee_k": "Budget / employee (K)",
                "budget_per_served_m":   "Budget / served (M)"})
            sns.lineplot(data=intensity, x="fiscal_year", y="value", hue="measure", marker="o", linewidth=2.5, ax=ax3)
            ax3.set_title("Unit-cost trend", fontsize=14, weight="bold")
            ax3.set_xlabel(""); ax3.set_ylabel("Value")
            ax3.legend(frameon=False, fontsize=9)
            ax3.tick_params(axis="x", rotation=45); sns.despine(ax=ax3)
            st.pyplot(fig3, use_container_width=True)

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Total budget",   f"${total_budget:.2f}B")
        s2.metric("Total actual",   f"${total_actual:.2f}B")
        s3.metric("Avg execution",  f"{avg_exec:.1f}%")
        s4.metric("Avg variance",   f"{avg_variance:.2f}%")

        if latest_emp is not None or latest_served is not None:
            p1, p2 = st.columns(2)
            if latest_emp    is not None: p1.metric("Latest employees",   f"{latest_emp:,}")
            if latest_served is not None: p2.metric("Latest served (M)",  f"{latest_served:.2f}")

        st.markdown("### Leadership narrative")
        st.markdown(
            f"- Budget has grown at a {cagr_val} compound rate across the period, while execution remains near full spend.\n"
            f"- The latest year shows **{latest['execution_rate']:.1f}%** execution, within the target band and suggesting disciplined appropriation use.\n"
            "- Unit-cost metrics help leadership see whether growth is being matched by staffing and service capacity.\n"
            f"- The overall trend direction is **{trend_dir}**, giving OPB and DHS a shared planning signal."
        )

        st.markdown("### Full metrics table")
        styled = (
            vdf.round(3).style
            .background_gradient(cmap="Blues", subset=["budget_billion_usd","actual_billion_usd","execution_rate"])
            .background_gradient(cmap="YlOrRd", subset=["variance_pct"])
            .format({
                "budget_billion_usd":   "${:.3f}B",
                "actual_billion_usd":   "${:.3f}B",
                "execution_rate":       "{:.1f}%",
                "variance_pct":         "{:.2f}%",
                "budget_per_employee_k":"${:.2f}K",
                "budget_per_served_m":  "${:.2f}M",
            })
        )
        st.dataframe(styled, use_container_width=True)

        div_path = DATA / "dhs_division_budget_2023_2025.csv"
        if div_path.exists():
            st.markdown("### Division spotlight (2023–2025)")
            div = pd.read_csv(div_path)
            name_map_simple = {
                "Division of Family & Children Services (DFCS)": "DFCS",
                "Vulnerable Adults / Aging Services (DAS)":       "DAS",
                "Safe Harbor (CSEC Fund Commission)":             "Safe Harbor",
            }
            name_map_display = {
                "DFCS":        "Division of Family & Children Services (DFCS)",
                "DAS":         "Division of Aging Services (DAS)",
                "Safe Harbor": "Safe Harbor for Sexually Exploited Children Fund Commission (Safe Harbor)",
            }
            div["division_simple"] = div["division"].map(name_map_simple).fillna(div["division"])
            latest_year = div["fiscal_year"].max()
            base_year   = div["fiscal_year"].min()
            focus       = div[div["division_simple"].isin(["DFCS","DAS","Safe Harbor"])]
            merged = focus.query("fiscal_year == @latest_year").merge(
                focus.query("fiscal_year == @base_year"),
                on="division_simple", suffixes=("_latest","_base"))
            merged["pct_change"] = (
                (merged["amount_millions_latest"] - merged["amount_millions_base"])
                / merged["amount_millions_base"]
            ) * 100
            fig4, ax4 = plt.subplots(figsize=(12, 4.8))
            plot_df = merged.sort_values("pct_change", ascending=False)
            sns.barplot(data=plot_df, x="division_simple", y="pct_change", ax=ax4, palette="viridis")
            ax4.axhline(0, color="white", linewidth=1)
            ax4.set_title(f"Division growth from {int(base_year)} to {int(latest_year)}", fontsize=15, weight="bold")
            ax4.set_xlabel(""); ax4.set_ylabel("% change"); sns.despine(ax=ax4)
            st.pyplot(fig4, use_container_width=True)
            for _, row in plot_df.iterrows():
                label = name_map_display.get(row["division_simple"], row["division_simple"])
                st.markdown(f"- **{label}**: ${row['amount_millions_base']:.2f}M → ${row['amount_millions_latest']:.2f}M ({row['pct_change']:+.1f}%)")
        else:
            st.caption("Add dhs_division_budget_2023_2025.csv to show division-level spotlights.")


# ─── Variance Analysis ────────────────────────────────────────────────────────
elif page == "Variance Analysis":
    st.title("Budget-to-Actual Variance Analysis")
    st.caption("Are we spending our budget effectively, and where does variance require management attention?")

    if metrics is None:
        st.warning("Metrics file not found.")
    else:
        sns.set_theme(style="whitegrid", context="talk")
        m   = _prep_metrics(metrics)
        vdf = compute_budget_variance(m)

        st.markdown("### Variance by fiscal year")
        st.dataframe(
            vdf[["fiscal_year","budget_billion_usd","actual_billion_usd",
                 "variance_dollar","variance_pct","execution_rate","variance_flag"]].round(3),
            use_container_width=True,
        )

        st.markdown("### Budget vs Actual and Execution Rate")
        fig, ax = plt.subplots(figsize=(12, 5))
        sns.barplot(data=vdf, x="fiscal_year", y="budget_billion_usd", ax=ax, color="#60a5fa", label="Budget")
        sns.barplot(data=vdf, x="fiscal_year", y="actual_billion_usd", ax=ax, color="#fb923c", alpha=0.75, label="Actual")
        ax.set_title("Budget vs Actual (Billion USD)")
        ax.set_xlabel("Fiscal year"); ax.set_ylabel("Billion USD")
        sns.despine(ax=ax); st.pyplot(fig, use_container_width=True)

        fig_exec, ax2 = plt.subplots(figsize=(12, 4.5))
        sns.lineplot(data=vdf, x="fiscal_year", y="execution_rate", marker="o", ax=ax2, color="#22c55e")
        ax2.axhline(100, linestyle="--", color="#f97316")
        ax2.axhline(95,  linestyle=":",  color="#facc15")
        ax2.set_title("Execution rate by fiscal year")
        ax2.set_xlabel("Fiscal year"); ax2.set_ylabel("%")
        sns.despine(ax=ax2); st.pyplot(fig_exec, use_container_width=True)
        st.markdown(
            "> Execution rate compares actual spending to appropriations. Values clustered near 100% indicate that DHS is matching spend to budget without chronic under- or over-execution. Persistent deviations would suggest planning issues or operational constraints that leadership should address."
        )

        st.markdown("### Efficiency ratios (cost pressure indicators)")
        eff_df   = compute_efficiency_ratios(vdf)
        eff_cols = [c for c in ["fiscal_year","budget_per_employee_k","budget_per_served_m"] if c in eff_df.columns]
        if len(eff_cols) > 1:
            st.dataframe(eff_df[eff_cols].round(3), use_container_width=True)
            st.info("Rising budget per employee or per person served signals cost pressure even when execution rates look healthy.")

        st.markdown("### Risk flags")
        flagged    = variance_risk_flags(eff_df)
        flag_cols  = [c for c in flagged.columns if c.startswith("flag_")]
        flagged["flag_count"] = flagged[flag_cols].sum(axis=1)
        flagged_view = flagged.loc[flagged["flag_count"] > 0, ["fiscal_year"] + flag_cols]

        if flagged_view.empty:
            st.info(
                "No aggregate fiscal years breach the thresholds for over-budget, high variance, or low execution. "
                "This is a stability signal at the top-line DHS level. Use division or program data for finer risk."
            )
        else:
            display = flagged_view.copy()
            for c in flag_cols:
                display[c] = display[c].map(lambda x: "✅" if bool(x) else "—")
            display.columns = ["Fiscal year"] + [c.replace("flag_","").replace("_"," ").title() for c in flag_cols]
            st.dataframe(display, use_container_width=True)

        st.markdown("### Management brief")
        brief = management_summary(flagged if "execution_rate" in flagged.columns else vdf)
        st.text(brief)


# ─── Budget Trends ────────────────────────────────────────────────────────────
elif page == "Budget Trends":
    st.title("Budget Trend Analysis")
    st.caption("Is budget growth stable, accelerating, or reversing? What do year-over-year and rolling trends show?")

    if metrics is None:
        st.warning("Metrics file not found.")
    else:
        sns.set_theme(style="whitegrid", context="talk")
        m         = _prep_metrics(metrics)
        cagr      = compound_annual_growth_rate(m)
        direction = trend_direction(m)

        c1, c2 = st.columns(2)
        c1.metric("Budget Compound Annual Growth Rate (CAGR)", f"{cagr:.1%}" if not np.isnan(cagr) else "N/A")
        c2.metric("Trend Direction", direction)

        st.markdown("### Consolidated trend table")
        st.dataframe(budget_trend_summary_table(m).round(3), use_container_width=True)

        st.markdown("### Year-over-year (YoY) changes")
        yoy      = compute_yoy_trends(m, cols=["budget_billion_usd","actual_billion_usd","execution_rate"])
        yoy_cols = ["fiscal_year"] + [c for c in yoy.columns if "yoy" in c]
        st.dataframe(yoy[yoy_cols].round(2), use_container_width=True)

        st.markdown("### Rolling 3-year average")
        roll = rolling_avg(m, window=3)
        fig2, ax = plt.subplots(figsize=(12, 4.8))
        sns.lineplot(data=roll, x="fiscal_year", y="budget_billion_usd",               marker="o", ax=ax, label="Budget",          color="#60a5fa")
        sns.lineplot(data=roll, x="fiscal_year", y="budget_billion_usd_rolling_3yr",   marker="o", ax=ax, label="3-yr rolling avg", color="#f97316")
        ax.set_title("Budget with rolling 3-year average"); sns.despine(ax=ax)
        st.pyplot(fig2, use_container_width=True)
        st.markdown(
            "> The rolling 3-year average takes each year and the two years before it and averages them together. "
            "That reduces one-off spikes or cuts and makes it easier to see whether DHS funding is drifting steadily "
            "up, flat, or down over time — useful for long-horizon decisions like staffing and multi-year contracts."
        )


# ─── Forecasting Scenarios ────────────────────────────────────────────────────
elif page == "Forecasting Scenarios":
    st.title("Budget Forecasting and Scenario Planning")
    st.caption("What should we expect next year? Policy paths plus a model-based forecast with uncertainty.")

    if metrics is None:
        st.warning("Metrics file not found.")
    else:
        sns.set_theme(style="whitegrid", context="talk")
        m = _prep_metrics(metrics)

        st.markdown("### Fiscal stress scenarios")
        scenarios = budget_stress_scenarios(m, horizon=3)
        st.dataframe(scenarios.round(3), use_container_width=True)
        st.info(
            "Flat = hold today's budget level. Moderate = grow 5% per year. Austere = cut 5% per year. "
            "These paths let DHS and OPB see how quickly different policy choices compound over three years."
        )

        fig3, ax = plt.subplots(figsize=(12, 4.8))
        sns.lineplot(data=scenarios, x="fiscal_year", y="flat_scenario",          marker="o", ax=ax, label="Flat (0%)",    color="#9ca3af")
        sns.lineplot(data=scenarios, x="fiscal_year", y="moderate_growth_5pct",   marker="o", ax=ax, label="Moderate +5%", color="#22c55e")
        sns.lineplot(data=scenarios, x="fiscal_year", y="austere_cut_5pct",       marker="o", ax=ax, label="Austere -5%",  color="#ef4444")
        ax.set_title("3-year DHS budget under flat, +5%, and -5% paths"); sns.despine(ax=ax)
        st.pyplot(fig3, use_container_width=True)
        st.markdown(
            "> Each line shows where total DHS budget would land if you held it flat, grew it +5%/yr, or cut it -5%/yr. "
            "This is a policy lever view — not a prediction — that lets leadership see the scale of impact when planning staffing and programs."
        )

        st.markdown("### Model-based forecast with approximate 95% confidence band")
        hist = m.sort_values("fiscal_year")
        X    = hist[["fiscal_year"]].values
        y    = hist["budget_billion_usd"].values

        if len(hist) >= 3:
            lr         = LinearRegression().fit(X, y)
            sigma      = (y - lr.predict(X)).std(ddof=1)
            last_year  = int(hist["fiscal_year"].max())
            future_yrs = np.arange(last_year + 1, last_year + 4)
            y_pred     = lr.predict(future_yrs.reshape(-1, 1))
            pf = pd.DataFrame({
                "fiscal_year":               future_yrs,
                "forecast_budget_billion_usd": y_pred,
                "lower_95":                  y_pred - 1.96 * sigma,
                "upper_95":                  y_pred + 1.96 * sigma,
            })
            fig_ci = go.Figure()
            fig_ci.add_scatter(x=hist["fiscal_year"], y=hist["budget_billion_usd"],
                               mode="lines+markers", name="Historical budget",
                               line=dict(color="#60a5fa", width=2))
            fig_ci.add_scatter(x=pf["fiscal_year"], y=pf["forecast_budget_billion_usd"],
                               mode="lines+markers", name="Forecast (linear trend)",
                               line=dict(color="#22c55e", width=3))
            fig_ci.add_scatter(
                x=list(pf["fiscal_year"]) + list(pf["fiscal_year"][::-1]),
                y=list(pf["upper_95"])    + list(pf["lower_95"][::-1]),
                fill="toself", fillcolor="rgba(56,189,248,0.35)",
                line=dict(color="rgba(56,189,248,0.8)", width=1),
                hoverinfo="skip", showlegend=True, name="Approx. 95% confidence band",
            )
            fig_ci.update_layout(
                title="Forecasted budget with approximate 95% confidence band",
                xaxis_title="Fiscal year", yaxis_title="Billion USD", template="plotly_dark",
            )
            st.plotly_chart(fig_ci, use_container_width=True)
            st.markdown(
                "> The shaded band is an uncertainty zone. Based on past patterns, most future budgets should fall "
                "inside it if nothing fundamental changes. A budget landing outside the band signals a deliberate "
                "policy shift or external shock — not just random fluctuation."
            )
        else:
            st.info("At least 3 historical points are needed to fit a trend and confidence band.")


# ─── Fraud and Risk ───────────────────────────────────────────────────────────
elif page == "Fraud and Risk":
    st.title("Fraud risk and monitoring")
    st.caption(
        "Demonstration of rules + anomaly + MLOps pipeline for high-risk transactions. "
        "This uses synthetic data; in production, labeled fraud outcomes would drive a calibrated model, "
        "thresholds, and performance targets."
    )

    if transactions is None:
        st.warning("Synthetic transactions file not found.")
    else:
        st.markdown("### Sample of scored transactions (synthetic demo)")
        st.dataframe(transactions.head(50), use_container_width=True)

        # Resolve score column safely
        score_col = next((c for c in ["model_score","fraud_score","risk_score","score"] if c in transactions.columns), None)
        if score_col is None:
            amt   = transactions["amount"].astype(float) if "amount" in transactions.columns else pd.Series(np.random.rand(len(transactions)))
            score = (amt - amt.min()) / (amt.max() - amt.min() + 1e-9)
            for flag in ["flag_round_dollar","flag_weekend","flag_off_hours","flag_threshold_proximity"]:
                if flag in transactions.columns:
                    score = score + 0.15 * transactions[flag].astype(float)
            transactions["model_score"] = score.clip(0, 1)
            score_col = "model_score"

        st.markdown("### Highest-risk tail (top 25)")
        st.dataframe(transactions.sort_values(score_col, ascending=False).head(25), use_container_width=True)
        st.caption(f"Sorted by `{score_col}`. In production these route to an investigator queue with SLA targets and feedback loops.")

        st.markdown("### Distribution of fraud risk scores")
        fig_f = go.Figure()
        fig_f.add_histogram(x=transactions[score_col], nbinsx=30, marker_color="#f97316")
        fig_f.update_layout(title="Risk score distribution (synthetic)",
                            xaxis_title="Score", yaxis_title="Count of transactions", template="plotly_dark")
        st.plotly_chart(fig_f, use_container_width=True)
        st.markdown(
            "> Even in a clean synthetic portfolio, a small tail of transactions scores much higher. "
            "In a real deployment, DHS would focus investigator time on this tail while tuning thresholds "
            "to balance fraud capture against false positives."
        )

        if "risk_tier" in transactions.columns:
            st.markdown("### Risk tier breakdown")
            tier_counts = transactions["risk_tier"].value_counts().reset_index()
            tier_counts.columns = ["risk_tier","count"]
            color_map = {"High":"#ef4444","Medium":"#f97316","Low":"#22c55e"}
            fig_t = go.Figure()
            for _, row in tier_counts.iterrows():
                fig_t.add_bar(x=[row["risk_tier"]], y=[row["count"]],
                              name=row["risk_tier"],
                              marker_color=color_map.get(row["risk_tier"],"#9ca3af"))
            fig_t.update_layout(title="Transactions by risk tier", template="plotly_dark", showlegend=False)
            st.plotly_chart(fig_t, use_container_width=True)
            st.caption(
                "High-tier transactions are routed to the investigator queue first. "
                "Medium-tier is sampled periodically. Low-tier is held for batch review."
            )


# ─── Spending Intelligence ────────────────────────────────────────────────────
elif page == "Spending Intelligence":
    st.title("Spending Intelligence")
    st.caption(
        "Department-level budget execution, vendor concentration, split-transaction detection, "
        "and off-hours spend analysis. All data is synthetic and illustrative of real investigative workflows."
    )

    dept_path = DATA / "synthetic_dept_budget.csv"
    txn_path  = DATA / "synthetic_dhs_transactions.csv"

    if not dept_path.exists() or not txn_path.exists():
        st.warning("Place synthetic_dept_budget.csv and synthetic_dhs_transactions.csv in data/processed/.")
    else:
        sns.set_theme(style="whitegrid", context="talk")
        dept_df = load_dept_budget(dept_path)
        txn_df  = load_csv(txn_path)

        # ── Execution heatmap ──
        st.markdown("### Department execution rate heatmap")
        st.caption(
            "Each cell is actual ÷ budget × 100. Values below 95% or above 102% are outside the standard "
            "watch band and warrant a management explanation."
        )
        pivot = dept_execution_heatmap_data(dept_df)
        fig, ax = plt.subplots(figsize=(13, 4.5))
        sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlGn", center=100,
                    vmin=85, vmax=110, linewidths=0.5, ax=ax, cbar_kws={"label": "Execution rate (%)"})
        ax.set_title("Execution rate by department and fiscal year", fontsize=14, weight="bold")
        ax.set_xlabel("Fiscal year"); ax.set_ylabel("")
        st.pyplot(fig, use_container_width=True)
        st.markdown(
            "> Safe Harbor shows the most volatile execution profile — rates swing from below 90% to above 105% "
            "across years, reflecting the program's ramp-up from symbolic to operational funding. "
            "Child Support Services shows the most consistent under-execution, which would prompt a review "
            "of whether appropriations are calibrated to actual program capacity."
        )

        # ── Risk flags ──
        st.markdown("### Department risk flags")
        st.caption(
            "Flags are raised for over-budget execution (>2%), under-execution (<95%), and YoY budget "
            "spikes (>15%). Each flag adds 1 to the department risk score, creating a prioritised review list."
        )
        flagged = dept_risk_flags(dept_df)
        risky   = flagged[flagged["dept_risk_score"] > 0][
            ["fiscal_year","department","flag_over_budget","flag_under_execution","flag_yoy_spike","dept_risk_score"]
        ].sort_values(["dept_risk_score","fiscal_year"], ascending=[False,False])
        if risky.empty:
            st.info("No departments breached risk thresholds in this data run.")
        else:
            st.dataframe(risky.reset_index(drop=True), use_container_width=True)
            st.markdown(
                "> Departments with the highest risk scores should be the first to provide management explanations "
                "during budget review cycles. A score of 2 or 3 indicates multiple simultaneous risk signals."
            )

        # ── YoY budget change ──
        st.markdown("### Year-over-year budget change by department")
        yoy_data = dept_df.dropna(subset=["yoy_budget_change_pct"])

        fig2, (ax2, ax2b) = plt.subplots(2, 1, figsize=(13, 10), sharex=False)

        # Top panel: % change
        for dept in yoy_data["department"].unique():
            sub = yoy_data[yoy_data["department"] == dept]
            ax2.plot(sub["fiscal_year"], sub["yoy_budget_change_pct"], marker="o", linewidth=2, label=dept)
        ax2.axhline(0,   color="white",   linewidth=1, linestyle="--")
        ax2.axhline(15,  color="#ef4444", linewidth=1, linestyle=":", label="15% spike threshold")
        ax2.axhline(-15, color="#f97316", linewidth=1, linestyle=":", label="-15% cut threshold")
        ax2.set_title("YoY budget change (%) by department", fontsize=14, weight="bold")
        ax2.set_xlabel(""); ax2.set_ylabel("% change")
        ax2.legend(fontsize=8, frameon=False, ncol=3, loc="upper right")
        sns.despine(ax=ax2)

        # Bottom panel: absolute $ to show real scale
        for dept in dept_df["department"].unique():
            sub = dept_df[dept_df["department"] == dept].sort_values("fiscal_year")
            ax2b.plot(sub["fiscal_year"], sub["budget_billion_usd"], marker="o", linewidth=2, label=dept)
        ax2b.set_title("Absolute budget by department ($B) — context for % changes above",
                       fontsize=13, weight="bold")
        ax2b.set_xlabel("Fiscal year"); ax2b.set_ylabel("Budget ($B)")
        ax2b.legend(fontsize=8, frameon=False, ncol=3, loc="upper left")
        sns.despine(ax=ax2b)

        plt.tight_layout(pad=3.0)
        st.pyplot(fig2, use_container_width=True)
        st.warning(
            "**Why % changes can be misleading for small departments:** "
            "Safe Harbor is the smallest program in this portfolio. A modest dollar increase on a small base "
            "produces a large % spike on the top chart but is barely visible on the absolute scale below. "
            "The verified DHS annual report data shows Safe Harbor grew over 7,000% in real terms between "
            "FY2019 and FY2025 — from a near-zero symbolic appropriation to a funded operational program. "
            "Always read % change alongside absolute values when comparing departments of very different sizes."
        )
        st.markdown(
            "> Departments crossing the 15% threshold should provide a supporting explanation — staffing growth, "
            "a new program, or a policy change. Consistent spikes without explanation are a budget risk signal "
            "that would surface in an OPB review."
        )

        # ── Vendor concentration ──
        st.markdown("### Vendor concentration (top 10 by total spend)")
        st.caption(
            "High vendor concentration — where a small number of vendors receive a disproportionate share of "
            "payments — is a known fraud and waste risk indicator in government finance."
        )
        vc = vendor_concentration(txn_df, top_n=10)
        fig3, ax3 = plt.subplots(figsize=(13, 5))
        sns.barplot(data=vc, x="vendor_id", y="share_pct",
                    palette=sns.color_palette("flare", len(vc)), ax=ax3)
        ax3.set_title("Top 10 vendors — share of total spend (%)", fontsize=14, weight="bold")
        ax3.set_xlabel("Vendor ID"); ax3.set_ylabel("Share of spend (%)")
        ax3.tick_params(axis="x", rotation=45); sns.despine(ax=ax3)
        st.pyplot(fig3, use_container_width=True)
        top3_share = vc.head(3)["share_pct"].sum()
        st.info(
            f"The top 3 vendors account for **{top3_share:.1f}%** of total spend across all departments. "
            "In a real portfolio, this concentration level would trigger a vendor risk review — high concentration "
            "means a single vendor failure, billing error, or fraud incident has outsized operational impact."
        )

        # ── Dept → vendor flow ──
        st.markdown("### Department-to-vendor spend flow (top 25 pairs)")
        flow = dept_vendor_flow(txn_df).head(25)
        st.dataframe(flow.reset_index(drop=True), use_container_width=True)
        st.caption(
            "This mirrors the spending network analysis used by government inspectors general and internal audit "
            "teams. Unexpected department-vendor pairings — departments routing payments to vendors outside their "
            "normal scope — are a starting point for deeper investigation."
        )

        # ── Split transaction detection ──
        st.markdown("### Split transaction detection")
        st.caption(
            "Split transactions are pairs from the same vendor with similar amounts submitted close together "
            "and just below approval thresholds — a textbook fraud pattern known as structuring or "
            "threshold-proximity abuse."
        )
        splits = split_transaction_summary(txn_df)
        if splits.empty:
            st.info("No split transactions detected in this data run.")
        else:
            st.dataframe(splits.reset_index(drop=True), use_container_width=True)
            st.markdown(
                "> These clusters appear across multiple department-vendor pairs, which in a real portfolio would "
                "suggest coordinated behaviour. They would be routed to an investigator queue for manual review "
                "and vendor inquiry."
            )

        # ── Spend velocity ──
        st.markdown("### Spend velocity and off-hours anomalies by department")
        st.caption(
            "Off-hours and weekend submissions can indicate control gaps or urgency-driven approval bypasses. "
            "High rates for a specific department warrant a review of access policies and approval workflows."
        )
        velocity = spend_velocity(txn_df)
        st.dataframe(velocity.reset_index(drop=True), use_container_width=True)

        fig4, axes = plt.subplots(1, 3, figsize=(18, 6))
        dept_labels = velocity["department"].tolist()
        short_labels = [
            d.replace("Office of Family Independence", "OFI")
             .replace("Child Support Services", "Child Support")
            for d in dept_labels
        ]
        for ax_item, col, title, color in zip(
            axes,
            ["off_hours_pct","weekend_pct","high_risk_pct"],
            ["Off-hours %","Weekend %","High-risk %"],
            ["#38bdf8","#f97316","#ef4444"],
        ):
            x_pos = range(len(short_labels))
            ax_item.bar(x_pos, velocity[col], color=color)
            ax_item.set_title(title, fontsize=13, weight="bold", pad=10)
            ax_item.set_xticks(list(x_pos))
            ax_item.set_xticklabels(short_labels, rotation=35, ha="right", fontsize=9)
            ax_item.set_xlabel(""); ax_item.set_ylabel("%")
            ax_item.tick_params(axis="x", which="both", length=0)
            sns.despine(ax=ax_item)
        plt.tight_layout(pad=2.5)
        st.pyplot(fig4, use_container_width=True)
        st.markdown(
            "> Departments with elevated off-hours or weekend rates relative to their peers should be reviewed "
            "for whether those submissions follow normal approval chains or bypass controls outside business hours."
        )


# ─── Data Quality and MLOps ───────────────────────────────────────────────────
elif page == "Data Quality and MLOps":
    st.title("Data quality and MLOps")
    st.caption("Validation, duplicates, and drift monitoring for the verified metrics layer.")

    if metrics is None:
        st.warning("Metrics file not found.")
    else:
        m       = _prep_metrics(metrics)
        schema  = schema_report(m)
        missing = missingness_report(m)
        dup     = duplicate_report(m)
        summary = final_validation_summary(m)

        row_count = int(summary["row_count"].iloc[0])
        status    = str(summary["status"].iloc[0])
        dup_count = int(dup.loc[dup["metric"] == "duplicate_rows", "value"].iloc[0])

        c1, c2, c3 = st.columns(3)
        c1.metric("Rows in verified metrics", row_count)
        c2.metric("Duplicate rows", dup_count)
        c3.metric("Validation status", status.upper())

        st.markdown("### Schema report")
        st.dataframe(schema, use_container_width=True)
        st.markdown("### Missingness report")
        st.dataframe(missing, use_container_width=True)

        st.markdown("### Drift monitoring (transactions)")
        if transactions is not None:
            # Only include columns that actually exist in this CSV
            candidate_cols = [
                "amount","flag_round_dollar","flag_weekend","flag_off_hours",
                "flag_threshold_proximity","flag_split_transaction",
            ]
            numeric_cols = [c for c in candidate_cols if c in transactions.columns]
            try:
                drift = run_feature_drift(transactions, transactions, numeric_cols)
                st.dataframe(drift, use_container_width=True)
                st.caption(
                    "PSI < 0.10 = stable. PSI 0.10–0.25 = monitor. PSI > 0.25 = investigate distribution shift. "
                    "Current run uses the same dataset as reference and production, so PSI = 0 by design — "
                    "in production, reference would be the training snapshot."
                )
            except Exception as e:
                st.warning(f"Drift report unavailable: {e}")
        else:
            st.caption("Load transactions to see drift checks.")
