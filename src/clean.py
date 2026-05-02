"""
src/clean.py
------------
Load and clean the Stack Overflow survey CSV.
Handles multi-select columns, salary parsing, and missing values.
"""

import pandas as pd
import numpy as np
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "survey_results_public.csv")


# ── Column groups ──────────────────────────────────────────────────────────────

KEEP_COLS = [
    "ResponseId",
    "MainBranch",          # professional dev or not
    "Age",
    "Employment",
    "EdLevel",
    "YearsCode",
    "YearsCodePro",
    "DevType",
    "OrgSize",
    "Country",
    "ConvertedCompYearly",  # pre-converted annual USD salary (2023 dataset)
    "CompTotal",            # fallback for older datasets
    "Currency",
    "CompFreq",             # fallback for older datasets
    "LanguageHaveWorkedWith",
    "LanguageWantToWorkWith",
    "DatabaseHaveWorkedWith",
    "PlatformHaveWorkedWith",
    "WebframeHaveWorkedWith",
    "MiscTechHaveWorkedWith",
    "ToolsTechHaveWorkedWith",
    "NEWCollabToolsHaveWorkedWith",
    "OpSysProfessional use",
    "RemoteWork",
    "JobSat",
    "WorkExp",
    "SOVisitFreq",
    "AISelect",            # AI tool usage
    "AIBen",
]

MULTIVAL_COLS = [
    "DevType",
    "LanguageHaveWorkedWith",
    "LanguageWantToWorkWith",
    "DatabaseHaveWorkedWith",
    "PlatformHaveWorkedWith",
    "WebframeHaveWorkedWith",
    "MiscTechHaveWorkedWith",
    "ToolsTechHaveWorkedWith",
    "NEWCollabToolsHaveWorkedWith",
    "Employment",
]

# Salary conversion to annual USD (approximate)
CURRENCY_TO_USD = {
    "USD\tUnited States dollar": 1.0,
    "EUR\tEuro": 1.09,
    "GBP\tPound sterling": 1.27,
    "INR\tIndian rupee": 0.012,
    "CAD\tCanadian dollar": 0.74,
    "AUD\tAustralian dollar": 0.65,
    "BRL\tBrazilian real": 0.20,
    "PLN\tPolish zloty": 0.25,
    "SEK\tSwedish krona": 0.095,
    "CHF\tSwiss franc": 1.11,
}


# ── Loaders ────────────────────────────────────────────────────────────────────

def load_raw(path: str = DATA_PATH) -> pd.DataFrame:
    """Load raw CSV with only relevant columns."""
    available = pd.read_csv(path, nrows=0).columns.tolist()
    cols = [c for c in KEEP_COLS if c in available]
    df = pd.read_csv(path, usecols=cols, low_memory=False)
    print(f"✅ Loaded {len(df):,} rows × {len(df.columns)} columns")
    return df


def clean_salary(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise salary → annual USD.
    2023+ dataset uses ConvertedCompYearly (already annual USD).
    Older datasets fall back to CompTotal + CompFreq + Currency.
    """
    df = df.copy()

    # ── 2023+ path: ConvertedCompYearly already in USD ─────────────────────
    if "ConvertedCompYearly" in df.columns:
        df["SalaryUSD"] = pd.to_numeric(df["ConvertedCompYearly"], errors="coerce")

    # ── Older dataset fallback ──────────────────────────────────────────────
    elif "CompTotal" in df.columns and "CompFreq" in df.columns:
        freq_map = {"Yearly": 1, "Monthly": 12, "Weekly": 52}
        df["freq_mult"] = df["CompFreq"].map(freq_map).fillna(1)
        df["fx_rate"]   = df["Currency"].map(CURRENCY_TO_USD).fillna(np.nan)
        df["SalaryUSD"] = (
            pd.to_numeric(df["CompTotal"], errors="coerce")
            * df["freq_mult"]
            * df["fx_rate"]
        )
        df.drop(columns=["freq_mult", "fx_rate"], errors="ignore", inplace=True)

    else:
        df["SalaryUSD"] = np.nan

    # Clip extreme outliers (keep $10k–$500k)
    df["SalaryUSD"] = df["SalaryUSD"].where(
        df["SalaryUSD"].between(10_000, 500_000), np.nan
    )

    df.drop(columns=["ConvertedCompYearly", "CompTotal", "CompFreq", "Currency"],
            errors="ignore", inplace=True)
    return df


def clean_experience(df: pd.DataFrame) -> pd.DataFrame:
    """Convert YearsCode / YearsCodePro to numeric."""
    df = df.copy()
    for col in ["YearsCode", "YearsCodePro"]:
        if col in df.columns:
            df[col] = (
                df[col]
                .replace({"Less than 1 year": 0, "More than 50 years": 51})
                .pipe(pd.to_numeric, errors="coerce")
            )
    return df


def explode_multival(df: pd.DataFrame, col: str) -> pd.Series:
    """Return a Series of counts for a semicolon-separated multi-value column."""
    return (
        df[col]
        .dropna()
        .str.split(";")
        .explode()
        .str.strip()
        .value_counts()
    )


def clean(path: str = DATA_PATH) -> pd.DataFrame:
    """Full pipeline: load → clean → return analysis-ready DataFrame."""
    df = load_raw(path)
    df = clean_salary(df)
    df = clean_experience(df)

    # Professional devs only (optional — comment out to keep all respondents)
    if "MainBranch" in df.columns:
        df = df[df["MainBranch"] == "I am a developer by profession"]
        print(f"   After filtering to professional devs: {len(df):,} rows")

    print(f"   Salary data available for: {df['SalaryUSD'].notna().sum():,} respondents")
    return df


if __name__ == "__main__":
    df = clean()
    print(df.head())
    print(df.dtypes)