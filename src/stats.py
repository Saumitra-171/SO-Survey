"""
src/stats.py
------------
Hypothesis testing and statistical insights.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from scipy import stats

PALETTE = px.colors.qualitative.Bold


def ttest_remote_vs_onsite(df: pd.DataFrame) -> dict:
    """
    T-test: Do remote workers earn significantly more than on-site workers?
    Returns test result dict + interpretation string.
    """
    if "RemoteWork" not in df.columns:
        return {}

    remote   = df[df["RemoteWork"] == "Remote"]["SalaryUSD"].dropna()
    in_person = df[df["RemoteWork"] == "In-person"]["SalaryUSD"].dropna()

    t_stat, p_val = stats.ttest_ind(remote, in_person, equal_var=False)

    result = {
        "group_a": "Remote",
        "group_b": "In-person",
        "n_a": len(remote),
        "n_b": len(in_person),
        "median_a": remote.median(),
        "median_b": in_person.median(),
        "t_stat": t_stat,
        "p_value": p_val,
        "significant": p_val < 0.05,
    }
    result["interpretation"] = (
        f"Remote workers earn a median of ${remote.median():,.0f} vs "
        f"${in_person.median():,.0f} for in-person. "
        f"The difference is {'statistically significant' if p_val < 0.05 else 'NOT significant'} "
        f"(p={p_val:.4f})."
    )
    return result


def anova_salary_by_edlevel(df: pd.DataFrame) -> dict:
    """
    One-way ANOVA: Does education level significantly affect salary?
    """
    if "EdLevel" not in df.columns:
        return {}

    groups = {
        k: v["SalaryUSD"].dropna().values
        for k, v in df.groupby("EdLevel")
        if v["SalaryUSD"].notna().sum() > 30
    }
    if len(groups) < 2:
        return {}

    f_stat, p_val = stats.f_oneway(*groups.values())

    medians = {k: np.median(v) for k, v in groups.items()}
    return {
        "test": "One-way ANOVA",
        "f_stat": f_stat,
        "p_value": p_val,
        "significant": p_val < 0.05,
        "group_medians": medians,
        "interpretation": (
            f"ANOVA F={f_stat:.2f}, p={p_val:.4f}. "
            f"{'Education level significantly affects salary.' if p_val < 0.05 else 'No significant salary difference by education.'}"
        )
    }


def correlation_exp_salary(df: pd.DataFrame) -> dict:
    """Pearson correlation between experience and salary."""
    clean = df[["YearsCodePro", "SalaryUSD"]].dropna()
    r, p = stats.pearsonr(clean["YearsCodePro"], clean["SalaryUSD"])
    return {
        "r": r,
        "p_value": p,
        "n": len(clean),
        "interpretation": (
            f"Pearson r={r:.3f} (p={p:.4f}, n={len(clean):,}). "
            f"{'Strong' if abs(r) > 0.5 else 'Moderate' if abs(r) > 0.3 else 'Weak'} "
            f"{'positive' if r > 0 else 'negative'} correlation between experience and salary."
        )
    }


# ── Charts ─────────────────────────────────────────────────────────────────────

def salary_by_education_chart(df: pd.DataFrame) -> go.Figure:
    """Violin plot: salary distribution by education level."""
    if "EdLevel" not in df.columns:
        return go.Figure()

    order_map = {
        "Primary/elementary school": 1,
        "Secondary school": 2,
        "Some college/university study without earning a degree": 3,
        "Associate degree": 4,
        "Bachelor\u2019s degree": 5,
        "Master\u2019s degree": 6,
        "Professional degree": 7,
        "Other doctoral degree": 8,
    }
    plot_df = df.dropna(subset=["EdLevel", "SalaryUSD"]).copy()
    plot_df["EdOrder"] = plot_df["EdLevel"].map(order_map).fillna(9)
    plot_df = plot_df.sort_values("EdOrder")

    fig = px.violin(
        plot_df, x="EdLevel", y="SalaryUSD",
        box=True, points=False,
        title="Salary Distribution by Education Level",
        labels={"SalaryUSD": "Annual Salary (USD)", "EdLevel": ""},
        color="EdLevel", color_discrete_sequence=PALETTE,
    )
    fig.update_layout(showlegend=False, xaxis_tickangle=-30, height=500)
    return fig


def cohort_salary_heatmap(df: pd.DataFrame) -> go.Figure:
    """Heatmap: median salary by experience band × education level."""
    if "EdLevel" not in df.columns or "YearsCodePro" not in df.columns:
        return go.Figure()

    df2 = df.dropna(subset=["SalaryUSD", "EdLevel", "YearsCodePro"]).copy()
    df2["ExpBand"] = pd.cut(
        df2["YearsCodePro"],
        bins=[-1, 2, 5, 10, 20, 55],
        labels=["0-2 yrs", "3-5 yrs", "6-10 yrs", "11-20 yrs", "20+ yrs"]
    )

    pivot = (
        df2.pivot_table(values="SalaryUSD", index="EdLevel",
                        columns="ExpBand", aggfunc="median")
        .dropna(how="all")
    )

    fig = go.Figure(go.Heatmap(
        z=pivot.values / 1000,
        x=pivot.columns.astype(str),
        y=pivot.index,
        colorscale="Tealgrn",
        text=np.round(pivot.values / 1000, 1),
        texttemplate="$%{text}K",
        colorbar=dict(title="Median Salary ($K)"),
    ))
    fig.update_layout(
        title="Median Salary ($K) — Education × Experience",
        xaxis_title="Years of Experience",
        yaxis_title="",
        height=480,
    )
    return fig
