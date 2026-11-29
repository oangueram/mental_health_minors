"""
Data loading and preparation for the ESdE 2023 microdata.

- Computes the SDQ Total Difficulties Score and the binary target.
- Cleans non-response codes variable by variable using the official record design.
- Removes variables that leak information about the target.
- Builds engineered features without imputing anything (imputation happens inside the
  model pipelines, fitted on training data only).
"""
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.codebook import load_codebook, is_yes_no

SDQ_COLS = ["MSALMENT1", "MSALMENT2", "MSALMENT3", "MSALMENT4"]

# Variables that contain (or are a direct consequence of) the target
LEAKAGE_COLUMNS = [
    # Target and scales derived from the same SDQ questionnaire / quality of life
    "SDQ_TDS", "TARGET_RISK", *SDQ_COLS, "MSALMENT5", "MCALVIDA",
    # Prior mental-health diagnoses
    "B2_6am", "B2_6bm", "B2_6cm",   # Conduct / hyperactivity disorders
    "B2_7am", "B2_7bm", "B2_7cm",   # Mental disorders (depression, anxiety...)
    "B2_9am", "B2_9bm", "B2_9cm",   # Autism spectrum disorders
    # Limitation due to chronic conditions and type of condition (B4m = 2 "Mental", 3 "Both")
    "B3m", "B4m",
    # Psychotropics and unspecified medicines (ADHD medication would be recorded here)
    "H2_7am", "H2_7bm", "H2_15am", "H2_15bm",
    # Direct use of mental-health services
    "F8_2m", "I4_4m",
]

# Identifiers, weights, interview-flow variables and occupations (high-cardinality codes)
ADMIN_COLUMNS = [
    "IDENTHOGAR", "FACTORMENOR", "FACTORHOGAR", "NORDENm", "NORDEN", "NORDEN_Pref", "NORINF",
    "Informante_1a", "A9", "A7_2a", "A7_2m", "A8", "A5_otra",
    "B13", "B14", "B15_2", "B16_2", "B17", "B18", "B19a_2", "B19b_2", "B20a_2", "B20b_2",
    "B21a", "B21b",
    # "No answer" flags of multiple-choice questions
    "A4_3m", "C3_7m", "G10_8m", "L8_9m", "M2_4m", "D23_10", "D23_11",
    # Raw screen hours: only recorded if K3m/K4m = 3 (replaced by SCREEN_H_*)
    "K3bm", "K4bm",
]

# Approximate times per week for the T9L dictionary (6 categories + 9 = no answer)
FOOD_FREQ_PER_WEEK = {1: 7.0, 2: 5.0, 3: 3.0, 4: 1.5, 5: 0.5, 6: 0.0}
FOOD_HEALTHY = ["L9_1m", "L9_7m", "L9_4m", "L9_8m"]        # fruit, vegetables, fish, legumes
FOOD_UNHEALTHY = ["L9_11m", "L9_12m", "L9_13m", "L9_14m"]  # sweets, soft drinks, fast food, salty snacks


def clean_survey_codes(df, codebook):
    """Replace each variable's non-response codes with NaN and recode Yes/No to 1/0."""
    df = df.copy()
    for col in df.columns:
        entry = codebook.get(col)
        if entry is None:
            continue
        if entry["missing_codes"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].where(~df[col].isin(entry["missing_codes"]))
        if is_yes_no(entry):
            df[col] = pd.to_numeric(df[col], errors="coerce").map({1: 1.0, 2: 0.0})
        elif entry["dictionary"] in {"T1I", "T3I"}:
            # Unmet need: 1 = Yes; 2 = No and 3 = "Did not need it" become 0
            df[col] = pd.to_numeric(df[col], errors="coerce").map({1: 1.0, 2: 0.0, 3: 0.0})
        elif entry["dictionary"] == "TVIV":
            # Housing problems: 1 A lot / 2 Some / 3 None -> 2 / 1 / 0 (higher = worse)
            df[col] = pd.to_numeric(df[col], errors="coerce").map({1: 2.0, 2: 1.0, 3: 0.0})
    return df


def _screen_hours(category, hours):
    """K3m/K4m: 1 = none or almost none, 2 = less than one hour, 3 = one hour or more (hours in K3bm/K4bm)."""
    out = pd.Series(np.nan, index=category.index)
    out[category == 1] = 0.0
    out[category == 2] = 0.5
    out[category == 3] = hours[category == 3]
    return out


def add_engineered_features(X):
    """Row-wise engineered features (they learn nothing from the data, so they cannot leak)."""
    X = X.copy()

    if {"K3m", "K3bm", "K4m", "K4bm"}.issubset(X.columns):
        X["SCREEN_H_WEEKDAY"] = _screen_hours(X["K3m"], X["K3bm"])
        X["SCREEN_H_WEEKEND"] = _screen_hours(X["K4m"], X["K4bm"])
        X["SCREEN_H_AVG"] = (5 * X["SCREEN_H_WEEKDAY"] + 2 * X["SCREEN_H_WEEKEND"]) / 7
        if "K1m" in X.columns:
            X["RATIO_SCREEN_SLEEP"] = X["SCREEN_H_AVG"] / X["K1m"]

    if {"EDADm", "K1m"}.issubset(X.columns):
        # Midpoint of age-specific sleep recommendations (AASM / AEP): ages 3-5 10-13 h,
        # ages 6-12 9-12 h, ages 13-18 8-10 h
        rec = np.where(X["EDADm"] <= 5, 11.5, np.where(X["EDADm"] <= 12, 10.5, 9.0))
        X["SLEEP_DEFICIT"] = rec - X["K1m"]

    if {"NADULTOS", "NMENORES"}.issubset(X.columns):
        X["MINORS_PER_ADULT"] = X["NMENORES"] / X["NADULTOS"]

    healthy = [c for c in FOOD_HEALTHY if c in X.columns]
    unhealthy = [c for c in FOOD_UNHEALTHY if c in X.columns]
    if healthy and unhealthy:
        good = X[healthy].apply(lambda s: s.map(FOOD_FREQ_PER_WEEK)).mean(axis=1, skipna=True)
        bad = X[unhealthy].apply(lambda s: s.map(FOOD_FREQ_PER_WEEK)).mean(axis=1, skipna=True)
        X["DIET_UNHEALTHY_INDEX"] = (bad + 0.5) / (good + 0.5)

    return X


def load_and_preprocess_data(data_dir="data", risk_threshold=14, min_age=4, max_age=14):
    """
    Load ESdEmenor and ESdEhogar, compute the SDQ TDS and return
    X (not imputed), y, the TDS score and the survey weight (FACTORMENOR).
    """
    file_minors = os.path.join(data_dir, "ESdEmenor_2023.tab")
    file_hogar = os.path.join(data_dir, "ESdEhogar_2023.tab")
    if not os.path.exists(file_minors) or not os.path.exists(file_hogar):
        raise FileNotFoundError(
            f"Microdata not found in {data_dir}. Download them from INE (see the README)."
        )

    codebook = load_codebook(os.path.abspath(data_dir))
    df_minors = clean_survey_codes(pd.read_csv(file_minors, sep="\t"), codebook)
    df_hogar = clean_survey_codes(pd.read_csv(file_hogar, sep="\t"), codebook)

    # 1. Household reference person (one row per household)
    df_hogar_pr = df_hogar[df_hogar["A9"] == 1].copy()

    # 2. Age range where the SDQ is administered, complete questionnaire only
    df_minors = df_minors[df_minors["EDADm"].between(min_age, max_age)].copy()
    df_minors = df_minors[df_minors[SDQ_COLS].notna().all(axis=1)].copy()

    # 3. Total Difficulties Score (0-40) and binary target (borderline + abnormal)
    df_minors["SDQ_TDS"] = df_minors[SDQ_COLS].sum(axis=1)
    df_minors["TARGET_RISK"] = (df_minors["SDQ_TDS"] >= risk_threshold).astype(int)

    # 4. Merge child + household
    df = pd.merge(df_minors, df_hogar_pr, on="IDENTHOGAR", how="inner", suffixes=("", "_HOGAR"))

    y = df["TARGET_RISK"].copy()
    tds = df["SDQ_TDS"].copy()
    weights = df["FACTORMENOR"].copy()

    drop = [c for c in LEAKAGE_COLUMNS + ADMIN_COLUMNS if c in df.columns]
    drop += [c for c in df.columns if c.endswith("_HOGAR")]

    X = add_engineered_features(df)
    X = X.drop(columns=drop, errors="ignore")
    X = X.loc[:, X.notna().any()]  # drop fully empty columns

    return X, y, tds, weights


def split_data(X, y, weights=None, test_size=0.20, random_state=42):
    """Single train/test split shared by run_experiments.py, tune.py and the notebook."""
    idx_train, idx_test = train_test_split(
        X.index, test_size=test_size, random_state=random_state, stratify=y
    )
    out = (X.loc[idx_train], X.loc[idx_test], y.loc[idx_train], y.loc[idx_test])
    if weights is not None:
        out += (weights.loc[idx_train], weights.loc[idx_test])
    return out


def select_features(X_train, max_missing_pct=0.50):
    """Columns with <= max_missing_pct missing values, computed on the training set ONLY."""
    missing = X_train.isna().mean()
    return missing[missing <= max_missing_pct].index.tolist()


def weighted_prevalence(y, weights):
    """Prevalence weighted with the survey expansion factor."""
    return float(np.average(y, weights=weights))
