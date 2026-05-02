"""
src/eda.py
----------
Exploratory Data Analysis helpers.
Each function returns a Plotly figure — usable in notebooks AND Streamlit.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from src.clean import explode_multival

PALETTE = px.colors.qualitative.Bold


# ── Salary ─────────────────────────────────────────────────────────────────────

def salary_distribution(df: pd.DataFrame) -> go.Figure:
    """Histogram + KDE of annual USD salaries."""
    sal = df["SalaryUSD"].dropna()
    fig = px.histogram(
        sal, nbins=60,
        title="Annual Salary Distribution (USD)",
        labels={"value": "Salary (USD)", "count": "Respondents"},
        color_discrete_sequence=[PALETTE[0]],
    )
    fig.add_vline(x=sal.median(), line_dash="dash", line_color="crimson",
                  annotation_text=f"Median: ${sal.median():,.0f}")
    fig.update_layout(showlegend=False, bargap=0.05)
    return fig


def salary_by_country(df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Box plot of salary by top N countries."""
    top_countries = (
        df.dropna(subset=["SalaryUSD", "Country"])
        .groupby("Country")["SalaryUSD"]
        .median()
        .nlargest(top_n)
        .index
    )
    filtered = df[df["Country"].isin(top_countries)].dropna(subset=["SalaryUSD"])
    order = (
        filtered.groupby("Country")["SalaryUSD"].median()
        .sort_values(ascending=True).index.tolist()
    )
    fig = px.box(
        filtered, x="SalaryUSD", y="Country",
        category_orders={"Country": order},
        title=f"Salary Distribution – Top {top_n} Countries",
        labels={"SalaryUSD": "Annual Salary (USD)"},
        color="Country", color_discrete_sequence=PALETTE,
    )
    fig.update_layout(showlegend=False)
    return fig


def salary_by_experience(df: pd.DataFrame) -> go.Figure:
    """Scatter: years of professional experience vs salary."""
    plot_df = df.dropna(subset=["YearsCodePro", "SalaryUSD"]).copy()
    # Bin experience for cleaner visuals
    plot_df["ExpBin"] = pd.cut(
        plot_df["YearsCodePro"],
        bins=[0, 2, 5, 10, 20, 55],
        labels=["0-2", "3-5", "6-10", "11-20", "20+"]
    )
    stats = (
        plot_df.groupby("ExpBin", observed=True)["SalaryUSD"]
        .agg(["median", "mean", "count"])
        .reset_index()
    )
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=stats["ExpBin"].astype(str),
        y=stats["median"],
        name="Median Salary",
        marker_color=PALETTE[1],
        text=stats["median"].apply(lambda x: f"${x:,.0f}"),
        textposition="outside",
    ))
    fig.update_layout(
        title="Median Salary by Years of Professional Experience",
        xaxis_title="Years of Experience",
        yaxis_title="Median Annual Salary (USD)",
        showlegend=False,
    )
    return fig


# ── Technologies ───────────────────────────────────────────────────────────────

def top_languages(df: pd.DataFrame, col: str = "LanguageHaveWorkedWith",
                  top_n: int = 20) -> go.Figure:
    """Horizontal bar chart of most-used languages."""
    counts = explode_multival(df, col).head(top_n).sort_values()
    label = "Used" if "Have" in col else "Want to Learn"
    fig = go.Figure(go.Bar(
        x=counts.values,
        y=counts.index,
        orientation="h",
        marker_color=PALETTE[2],
        text=counts.values,
        textposition="outside",
    ))
    fig.update_layout(
        title=f"Top {top_n} Languages ({label})",
        xaxis_title="# Respondents",
        yaxis_title="",
        height=500,
    )
    return fig


def language_salary_heatmap(df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Median salary for each top language."""
    lang_col = "LanguageHaveWorkedWith"
    rows = []
    for _, row in df[["SalaryUSD", lang_col]].dropna().iterrows():
        for lang in str(row[lang_col]).split(";"):
            rows.append({"Language": lang.strip(), "SalaryUSD": row["SalaryUSD"]})
    lang_df = pd.DataFrame(rows)
    stats = (
        lang_df.groupby("Language")["SalaryUSD"]
        .agg(median="median", count="count")
        .query("count >= 200")
        .nlargest(top_n, "median")
        .reset_index()
        .sort_values("median")
    )
    fig = go.Figure(go.Bar(
        x=stats["median"],
        y=stats["Language"],
        orientation="h",
        marker=dict(
            color=stats["median"],
            colorscale="Tealgrn",
            showscale=True,
            colorbar=dict(title="Median USD"),
        ),
        text=stats["median"].apply(lambda x: f"${x:,.0f}"),
        textposition="outside",
    ))
    fig.update_layout(
        title=f"Top {top_n} Languages by Median Salary (min 200 respondents)",
        xaxis_title="Median Annual Salary (USD)",
        height=480,
    )
    return fig


def devtype_distribution(df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Bar chart of developer type breakdown."""
    counts = explode_multival(df, "DevType").head(top_n).sort_values()
    fig = go.Figure(go.Bar(
        x=counts.values,
        y=counts.index,
        orientation="h",
        marker_color=PALETTE[4],
    ))
    fig.update_layout(
        title="Developer Role Distribution",
        xaxis_title="# Respondents",
        height=480,
    )
    return fig


# ── Remote Work & Job Satisfaction ─────────────────────────────────────────────

def remote_work_pie(df: pd.DataFrame) -> go.Figure:
    """Pie chart of remote work preferences."""
    counts = df["RemoteWork"].value_counts()
    fig = px.pie(
        values=counts.values,
        names=counts.index,
        title="Remote Work Arrangement",
        color_discrete_sequence=PALETTE,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return fig


def job_satisfaction_bar(df: pd.DataFrame) -> go.Figure:
    """Job satisfaction distribution."""
    if "JobSat" not in df.columns:
        return go.Figure()
    order = [
        "Very dissatisfied", "Slightly dissatisfied",
        "Neither satisfied nor dissatisfied",
        "Slightly satisfied", "Very satisfied"
    ]
    counts = df["JobSat"].value_counts().reindex(
        [o for o in order if o in df["JobSat"].unique()]
    )
    colors = ["#d62728", "#ff7f0e", "#aec7e8", "#98df8a", "#2ca02c"]
    fig = go.Figure(go.Bar(
        x=counts.index,
        y=counts.values,
        marker_color=colors[:len(counts)],
        text=counts.values,
        textposition="outside",
    ))
    fig.update_layout(
        title="Job Satisfaction Distribution",
        xaxis_title="",
        yaxis_title="# Respondents",
    )
    return fig


# ── AI Tool Adoption ───────────────────────────────────────────────────────────

def ai_adoption(df: pd.DataFrame) -> go.Figure:
    """Bar chart of AI tool usage sentiment."""
    if "AISelect" not in df.columns:
        return go.Figure()
    counts = df["AISelect"].value_counts()
    fig = px.bar(
        x=counts.index, y=counts.values,
        title="AI Tool Adoption Among Developers",
        labels={"x": "", "y": "# Respondents"},
        color=counts.index,
        color_discrete_sequence=PALETTE,
    )
    fig.update_layout(showlegend=False)
    return fig
