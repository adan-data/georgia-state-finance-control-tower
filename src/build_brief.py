from pathlib import Path
import pandas as pd


def build_brief(df: pd.DataFrame, out_file='docs/monthly_management_brief.md'):
    top_over = df.sort_values('variance_pct', ascending=False).head(5)
    top_under = df.sort_values('variance_pct', ascending=True).head(5)
    lines = ['# Monthly Management Brief', '', '## Top Over-Budget Items']
    for _, r in top_over.iterrows():
        lines.append(f"- {r.get('agency','Unknown')}: variance_pct={r.get('variance_pct')}")
    lines += ['', '## Top Under-Execution Items']
    for _, r in top_under.iterrows():
        lines.append(f"- {r.get('agency','Unknown')}: variance_pct={r.get('variance_pct')}")
    Path(out_file).write_text('
'.join(lines))
