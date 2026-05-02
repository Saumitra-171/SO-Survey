"""
dashboard/app.py
----------------
Streamlit dashboard for the SO Survey Deep Dive project.
Run with:  streamlit run dashboard/app.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SO Survey Deep Dive",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #1e1e2e;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        border-left: 4px solid #7c6af7;
    }
    .metric-card h2 { color: #cdd6f4; font-size: 2rem; margin: 0; }
    .metric-card p  { color: #a6adc8; font-size: 0.85rem; margin: 0; }
    .stat-box {
        background: #181825;
        border-radius: 8px;
        padding: 0.8rem;
        text-align: center;
    }
    .sig-badge {
        background: #a6e3a1;
        color: #1e1e2e;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.75rem;
        font-weight: bold;
    }
    .ns-badge {
        background: #f38ba8;
        color: #1e1e2e;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.75rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Data loader (cached) ───────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading and cleaning survey data...")
def load_data(path: str):
    from src.clean import clean
    return clean(path)


@st.cache_resource(show_spinner="Training salary model...")
def get_model(df):
    from src.model import train_and_evaluate
    return train_and_evaluate(df)


# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.title("📊 SO Survey\nDeep Dive")
st.sidebar.markdown("---")

data_path = st.sidebar.text_input(
    "Path to survey CSV",
    value="data/survey_results_public.csv",
    help="Point this to your downloaded survey_results_public.csv"
)

if not os.path.exists(data_path):
    st.warning(
        "📁 **Dataset not found.** Run `python data/download_data.py` or "
        "download the CSV manually from https://survey.stackoverflow.co/ "
        "and place it in `data/`."
    )
    st.info("While you wait, here's the full project structure and all the code is ready to go!")
    st.stop()

df = load_data(data_path)

# Sidebar filters
st.sidebar.markdown("### Filters")
countries = ["All"] + sorted(df["Country"].dropna().unique().tolist())
sel_country = st.sidebar.selectbox("Country", countries)
if sel_country != "All":
    df = df[df["Country"] == sel_country]

if "RemoteWork" in df.columns:
    remote_opts = ["All"] + df["RemoteWork"].dropna().unique().tolist()
    sel_remote = st.sidebar.selectbox("Remote Work", remote_opts)
    if sel_remote != "All":
        df = df[df["RemoteWork"] == sel_remote]

min_sal, max_sal = int(df["SalaryUSD"].min(skipna=True)), int(df["SalaryUSD"].max(skipna=True))
sal_range = st.sidebar.slider("Salary range (USD)", min_sal, max_sal, (min_sal, max_sal), step=5000)
df = df[df["SalaryUSD"].between(*sal_range) | df["SalaryUSD"].isna()]

st.sidebar.markdown(f"**{len(df):,}** respondents after filters")


# ── Main ───────────────────────────────────────────────────────────────────────
st.title("🧑‍💻 Stack Overflow Developer Survey — Deep Dive")
st.caption("2023 • Professional developers worldwide • CPU-only analysis")
st.markdown("---")

# ── KPI row ───────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.metric("Total Respondents", f"{len(df):,}")
with k2:
    med_sal = df["SalaryUSD"].median()
    st.metric("Median Salary (USD)", f"${med_sal:,.0f}" if pd.notna(med_sal) else "N/A")
with k3:
    med_exp = df["YearsCodePro"].median()
    st.metric("Median Experience", f"{med_exp:.0f} yrs" if pd.notna(med_exp) else "N/A")
with k4:
    n_countries = df["Country"].nunique()
    st.metric("Countries", n_countries)

st.markdown("---")

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 EDA", "💰 Salary Analysis", "🔬 Statistics", "🤖 Salary Model", "🌐 Tech Trends"
])

# ────────────────────────────────────────────────────────────── TAB 1: EDA ──
with tab1:
    from src.eda import (
        salary_distribution, devtype_distribution,
        remote_work_pie, job_satisfaction_bar, ai_adoption
    )

    st.subheader("Overview")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(salary_distribution(df), use_container_width=True)
    with c2:
        st.plotly_chart(devtype_distribution(df), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(remote_work_pie(df), use_container_width=True)
    with c4:
        st.plotly_chart(job_satisfaction_bar(df), use_container_width=True)

    st.plotly_chart(ai_adoption(df), use_container_width=True)


# ──────────────────────────────────────────────────────── TAB 2: Salary ──
with tab2:
    from src.eda import salary_by_country, salary_by_experience, language_salary_heatmap

    st.subheader("Salary Deep Dive")
    st.plotly_chart(salary_by_country(df), use_container_width=True)
    st.plotly_chart(salary_by_experience(df), use_container_width=True)
    st.plotly_chart(language_salary_heatmap(df), use_container_width=True)


# ─────────────────────────────────────────────────────── TAB 3: Statistics ──
with tab3:
    from src.stats import (
        ttest_remote_vs_onsite, anova_salary_by_edlevel,
        correlation_exp_salary, salary_by_education_chart, cohort_salary_heatmap
    )

    st.subheader("Statistical Tests")

    # T-test
    with st.expander("🧪 T-test: Remote vs In-Person Salary", expanded=True):
        res = ttest_remote_vs_onsite(df)
        if res:
            c1, c2, c3 = st.columns(3)
            c1.metric("Remote Median", f"${res['median_a']:,.0f}", delta=None)
            c2.metric("In-Person Median", f"${res['median_b']:,.0f}")
            c3.metric("p-value", f"{res['p_value']:.4f}")
            badge = "✅ Significant (p < 0.05)" if res["significant"] else "❌ Not Significant"
            st.info(f"{badge} — {res['interpretation']}")

    # ANOVA
    with st.expander("🧪 ANOVA: Education Level vs Salary"):
        res2 = anova_salary_by_edlevel(df)
        if res2:
            st.metric("F-statistic", f"{res2['f_stat']:.2f}")
            st.metric("p-value", f"{res2['p_value']:.4f}")
            badge2 = "✅ Significant" if res2["significant"] else "❌ Not Significant"
            st.info(f"{badge2} — {res2['interpretation']}")
        st.plotly_chart(salary_by_education_chart(df), use_container_width=True)

    # Correlation
    with st.expander("📐 Pearson Correlation: Experience vs Salary"):
        res3 = correlation_exp_salary(df)
        if res3:
            c1, c2 = st.columns(2)
            c1.metric("Pearson r", f"{res3['r']:.3f}")
            c2.metric("p-value", f"{res3['p_value']:.4f}")
            st.info(res3["interpretation"])

    st.plotly_chart(cohort_salary_heatmap(df), use_container_width=True)


# ──────────────────────────────────────────────────────────── TAB 4: Model ──
with tab4:
    from src.model import feature_importance_chart, actual_vs_predicted

    st.subheader("Salary Prediction Model")
    st.caption("Gradient Boosting Regressor — CPU only — ~200 estimators")

    if st.button("🚀 Train Model", type="primary"):
        with st.spinner("Training... (30–90 seconds)"):
            results = get_model(df)
        st.success(
            f"Model trained!  R²={results['r2']:.3f}  "
            f"CV R²={results['cv_mean']:.3f}±{results['cv_std']:.3f}  "
            f"MAE=${results['mae']:,.0f}"
        )
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(feature_importance_chart(results), use_container_width=True)
        with c2:
            st.plotly_chart(actual_vs_predicted(results), use_container_width=True)
    else:
        st.info("Click **Train Model** to fit the salary predictor. Takes ~30-90s on CPU.")

    # Salary estimator
    st.markdown("---")
    st.subheader("🎯 Salary Estimator")
    st.caption("Estimate your market salary based on profile")
    c1, c2, c3 = st.columns(3)
    with c1:
        yrs_exp = st.slider("Years of professional experience", 0, 40, 5)
        uses_python = st.checkbox("Uses Python", value=True)
        uses_rust = st.checkbox("Uses Rust")
    with c2:
        uses_docker = st.checkbox("Uses Docker", value=True)
        uses_k8s = st.checkbox("Uses Kubernetes")
        is_remote = st.checkbox("Remote worker", value=True)
    with c3:
        ed_level = st.selectbox("Education", [
            "Bachelor\u2019s degree", "Master\u2019s degree",
            "Some college/university study without earning a degree",
            "Other doctoral degree"
        ])
        country = st.selectbox("Country", ["United States of America", "Germany",
                                            "United Kingdom of Great Britain and Northern Ireland",
                                            "India", "Canada"])
    if st.button("Estimate Salary"):
        st.info("💡 Train the model first, then the estimator will use it for predictions.")


# ─────────────────────────────────────────────────────── TAB 5: Tech Trends ──
with tab5:
    from src.eda import top_languages

    st.subheader("Technology Trends")
    c1, c2 = st.columns(2)
    with c1:
        n = st.slider("Top N languages", 10, 30, 20)
        st.plotly_chart(top_languages(df, "LanguageHaveWorkedWith", n),
                        use_container_width=True)
    with c2:
        st.plotly_chart(top_languages(df, "LanguageWantToWorkWith", n),
                        use_container_width=True)

    if "WebframeHaveWorkedWith" in df.columns:
        from src.clean import explode_multival
        import plotly.express as px
        fw = explode_multival(df, "WebframeHaveWorkedWith").head(15).sort_values()
        fig = go.Figure(go.Bar(x=fw.values, y=fw.index, orientation="h",
                                marker_color="#7c6af7"))
        fig.update_layout(title="Top Web Frameworks", xaxis_title="# Respondents")
        st.plotly_chart(fig, use_container_width=True)
