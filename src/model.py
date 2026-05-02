"""
src/model.py
------------
Salary prediction model + feature importance analysis.
Uses scikit-learn — 100% CPU, no GPU needed.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings("ignore")

PALETTE = px.colors.qualitative.Bold


# ── Feature Engineering ────────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer features for salary prediction.
    Returns a clean feature matrix + target Series.
    """
    feat = df.copy()

    # Binary flags from multi-value columns
    for lang in ["Python", "JavaScript", "Rust", "Go", "TypeScript", "SQL"]:
        col = "LanguageHaveWorkedWith"
        if col in feat.columns:
            feat[f"lang_{lang}"] = feat[col].str.contains(
                lang, na=False, case=False).astype(int)

    for tool in ["Docker", "Kubernetes", "AWS", "Azure", "Google Cloud"]:
        col = "ToolsTechHaveWorkedWith"
        if col in feat.columns:
            feat[f"tool_{lang_clean(tool)}"] = feat[col].str.contains(
                tool, na=False, case=False).astype(int)

    # Remote work flag
    if "RemoteWork" in feat.columns:
        feat["is_remote"] = (feat["RemoteWork"] == "Remote").astype(int)
        feat["is_hybrid"] = (feat["RemoteWork"] == "Hybrid (some remote, some in-person)").astype(int)

    # Experience bins
    if "YearsCodePro" in feat.columns:
        feat["exp_senior"] = (feat["YearsCodePro"] >= 10).astype(int)
        feat["exp_mid"]    = feat["YearsCodePro"].between(3, 9).astype(int)

    return feat


def lang_clean(s: str) -> str:
    return s.lower().replace(" ", "_")


def prepare_xy(df: pd.DataFrame):
    """
    Build X (features) and y (log salary) for modelling.
    Returns X_df, y, feature_names
    """
    feat = build_features(df)
    target = "SalaryUSD"

    # Select numeric + flag features
    num_cols = ["YearsCode", "YearsCodePro"]
    bin_cols = [c for c in feat.columns if c.startswith(("lang_", "tool_", "is_", "exp_"))]
    cat_cols = ["EdLevel", "OrgSize", "Country"]

    all_cols = num_cols + bin_cols + cat_cols
    all_cols = [c for c in all_cols if c in feat.columns]

    model_df = feat[all_cols + [target]].dropna(subset=[target])
    X = model_df[all_cols]
    y = np.log1p(model_df[target])  # log-transform for better distribution

    return X, y, all_cols, num_cols, cat_cols


# ── Pipeline ───────────────────────────────────────────────────────────────────

def build_pipeline(num_cols, cat_cols):
    num_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_transformer, num_cols),
        ("cat", cat_transformer, cat_cols),
    ], remainder="passthrough")

    model = Pipeline([
        ("prep", preprocessor),
        ("reg", GradientBoostingRegressor(
            n_estimators=200, max_depth=4,
            learning_rate=0.05, subsample=0.8,
            random_state=42
        )),
    ])
    return model


# ── Training & Evaluation ──────────────────────────────────────────────────────

def train_and_evaluate(df: pd.DataFrame) -> dict:
    """
    Train salary model, return metrics + fitted pipeline.
    """
    X, y, all_cols, num_cols, cat_cols = prepare_xy(df)
    bin_cols = [c for c in all_cols if c not in num_cols + cat_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    pipe = build_pipeline(num_cols, cat_cols)
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    mae = mean_absolute_error(np.expm1(y_test), np.expm1(y_pred))
    r2  = r2_score(y_test, y_pred)

    # Cross-val R²
    cv_scores = cross_val_score(pipe, X, y, cv=5, scoring="r2")

    print(f"✅ Model trained on {len(X_train):,} rows")
    print(f"   Test R²:  {r2:.3f}")
    print(f"   CV R²:    {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    print(f"   Test MAE: ${mae:,.0f}")

    return {
        "pipeline": pipe,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "r2": r2,
        "mae": mae,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
        "all_cols": all_cols,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
    }


# ── Feature Importance ─────────────────────────────────────────────────────────

def feature_importance_chart(results: dict, top_n: int = 20) -> go.Figure:
    """Plot feature importances from the trained model."""
    pipe = results["pipeline"]
    reg = pipe.named_steps["reg"]
    prep = pipe.named_steps["prep"]

    # Get feature names after preprocessing
    try:
        ohe_names = prep.named_transformers_["cat"]["ohe"].get_feature_names_out(
            results["cat_cols"]
        ).tolist()
    except Exception:
        ohe_names = []

    num_names = results["num_cols"]
    bin_names = [c for c in results["all_cols"]
                 if c not in results["num_cols"] + results["cat_cols"]]

    feature_names = num_names + ohe_names + bin_names

    importances = reg.feature_importances_
    n = min(len(feature_names), len(importances))
    imp_df = pd.DataFrame({
        "feature": feature_names[:n],
        "importance": importances[:n]
    }).nlargest(top_n, "importance").sort_values("importance")

    fig = go.Figure(go.Bar(
        x=imp_df["importance"],
        y=imp_df["feature"],
        orientation="h",
        marker=dict(
            color=imp_df["importance"],
            colorscale="Blues",
            showscale=False,
        ),
        text=imp_df["importance"].apply(lambda x: f"{x:.3f}"),
        textposition="outside",
    ))
    fig.update_layout(
        title=f"Top {top_n} Features Driving Salary",
        xaxis_title="Feature Importance",
        height=550,
    )
    return fig


def actual_vs_predicted(results: dict) -> go.Figure:
    """Scatter plot of actual vs predicted salaries."""
    actual = np.expm1(results["y_test"]) / 1000
    pred   = np.expm1(results["y_pred"]) / 1000

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=actual, y=pred, mode="markers",
        marker=dict(size=4, color=PALETTE[0], opacity=0.4),
        name="Predictions",
    ))
    lim = max(actual.max(), pred.max()) * 1.05
    fig.add_trace(go.Scatter(
        x=[0, lim], y=[0, lim],
        mode="lines", line=dict(color="crimson", dash="dash"),
        name="Perfect fit",
    ))
    fig.update_layout(
        title=f"Actual vs Predicted Salary   R²={results['r2']:.3f}  MAE=${results['mae']:,.0f}",
        xaxis_title="Actual Salary ($K)",
        yaxis_title="Predicted Salary ($K)",
    )
    return fig
