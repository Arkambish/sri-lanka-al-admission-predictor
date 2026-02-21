#!/usr/bin/env python3
"""A/L 2020 university competitiveness modeling (XGBoost + SHAP)."""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from xgboost import XGBClassifier


EXPECTED_COLUMNS = [
    "index",
    "stream",
    "Zscore",
    "district_rank",
    "island_rank",
    "al_year",
    "sub1",
    "sub1_r",
    "sub2",
    "sub2_r",
    "sub3",
    "sub3_r",
    "cgt_r",
    "ge_r",
    "syllabus",
    "birth_day",
    "birth_month",
    "birth_year",
    "gender",
]
VALID_STREAMS = [
    "ARTS",
    "BIOLOGICAL SCIENCE",
    "BIOSYSTEMS TECHNOLOGY",
    "COMMERCE",
    "ENGINEERING TECHNOLOGY",
    "PHYSICAL SCIENCE",
]
DISTRICTS = [
    "AMPARA",
    "ANURADHAPURA",
    "BADULLA",
    "BATTICALOA",
    "COLOMBO",
    "GALLE",
    "GAMPAHA",
    "HAMBANTOTA",
    "JAFFNA",
    "KALUTARA",
    "KANDY",
    "KEGALLE",
    "KILINOCHCHI",
    "KURUNEGALA",
    "MANNAR",
    "MATALE",
    "MATARA",
    "MONARAGALA",
    "MULLAITIVU",
    "NUWARA ELIYA",
    "POLONNARUWA",
    "PUTTALAM",
    "RATNAPURA",
    "TRINCOMALEE",
    "VAVUNIYA",
]
GRADE_POINTS = {
    "A": 5,
    "A.1": 5,
    "B": 4,
    "C": 3,
    "S": 2,
    "F": 1,
    "ABSENT": 0,
    "WITHHELD": 0,
}
BAND_DISPLAY = {
    "very_high": "Very High Competitiveness (Top 10%)",
    "high": "High Competitiveness (Top 10-25%)",
    "medium": "Moderate Competitiveness (Top 25-50%)",
    "emerging": "Developing Competitiveness (Lower 50%)",
}
UNIVERSITY_CATALOG = {
    "ARTS": {
        "high": [
            "University of Colombo (Arts)",
            "University of Peradeniya (Arts)",
            "University of Kelaniya (Arts)",
        ],
        "mid": [
            "University of Sri Jayewardenepura (Humanities)",
            "University of Ruhuna (Arts)",
            "University of Jaffna (Arts)",
        ],
        "safe": [
            "Sabaragamuwa University (Social Sciences)",
            "Rajarata University (Humanities)",
            "South Eastern University (Arts)",
        ],
    },
    "BIOLOGICAL SCIENCE": {
        "high": [
            "University of Colombo (Medicine/Science)",
            "University of Peradeniya (Medicine/Science)",
            "University of Sri Jayewardenepura (Medical Sciences)",
        ],
        "mid": [
            "University of Kelaniya (Science)",
            "University of Ruhuna (Medicine/Science)",
            "University of Jaffna (Science)",
        ],
        "safe": [
            "Rajarata University (Applied Sciences)",
            "Wayamba University (Science)",
            "Eastern University (Science)",
        ],
    },
    "BIOSYSTEMS TECHNOLOGY": {
        "high": [
            "University of Sri Jayewardenepura (Technology)",
            "University of Kelaniya (Technology)",
            "University of Ruhuna (Agriculture Technology)",
        ],
        "mid": [
            "Wayamba University (Agriculture)",
            "Rajarata University (Agriculture)",
            "Uva Wellassa University (Biosystems)",
        ],
        "safe": [
            "Sabaragamuwa University (Agricultural Sciences)",
            "Eastern University (Technology)",
            "South Eastern University (Technology)",
        ],
    },
    "COMMERCE": {
        "high": [
            "University of Sri Jayewardenepura (Management)",
            "University of Colombo (Management & Finance)",
            "University of Kelaniya (Commerce)",
        ],
        "mid": [
            "University of Peradeniya (Management)",
            "University of Ruhuna (Management)",
            "University of Jaffna (Management)",
        ],
        "safe": [
            "South Eastern University (Management)",
            "Sabaragamuwa University (Management)",
            "University of Vavuniya (Management)",
        ],
    },
    "ENGINEERING TECHNOLOGY": {
        "high": [
            "University of Moratuwa (Technology)",
            "University of Sri Jayewardenepura (Technology)",
            "University of Kelaniya (Technology)",
        ],
        "mid": [
            "University of Ruhuna (Technology)",
            "Rajarata University (Technology)",
            "Uva Wellassa University (Technology)",
        ],
        "safe": [
            "Sabaragamuwa University (Technology)",
            "Wayamba University (Technology)",
            "South Eastern University (Technology)",
        ],
    },
    "PHYSICAL SCIENCE": {
        "high": [
            "University of Moratuwa (Engineering)",
            "University of Peradeniya (Engineering)",
            "University of Colombo (Science)",
        ],
        "mid": [
            "University of Ruhuna (Engineering)",
            "University of Sri Jayewardenepura (Science)",
            "University of Kelaniya (Science)",
        ],
        "safe": [
            "University of Jaffna (Science)",
            "University of Rajarata (Science)",
            "University of Sabaragamuwa (Science)",
        ],
    },
}
DISTRICT_UNIVERSITY_PRIORITY = {
    "COLOMBO": ["University of Colombo", "University of Sri Jayewardenepura", "University of Moratuwa"],
    "GAMPAHA": ["University of Kelaniya", "University of Colombo", "University of Sri Jayewardenepura"],
    "KALUTARA": ["University of Colombo", "University of Sri Jayewardenepura", "University of Moratuwa"],
    "KANDY": ["University of Peradeniya"],
    "MATALE": ["University of Peradeniya", "Rajarata University"],
    "NUWARA ELIYA": ["University of Peradeniya", "Sabaragamuwa University"],
    "GALLE": ["University of Ruhuna"],
    "MATARA": ["University of Ruhuna"],
    "HAMBANTOTA": ["University of Ruhuna", "Sabaragamuwa University"],
    "JAFFNA": ["University of Jaffna", "University of Vavuniya"],
    "KILINOCHCHI": ["University of Jaffna", "University of Vavuniya"],
    "MANNAR": ["University of Vavuniya", "University of Jaffna"],
    "MULLAITIVU": ["University of Vavuniya", "University of Jaffna"],
    "VAVUNIYA": ["University of Vavuniya", "University of Jaffna"],
    "BATTICALOA": ["Eastern University"],
    "AMPARA": ["South Eastern University", "Eastern University"],
    "TRINCOMALEE": ["Eastern University"],
    "ANURADHAPURA": ["Rajarata University", "Wayamba University"],
    "POLONNARUWA": ["Rajarata University", "Eastern University"],
    "KURUNEGALA": ["Wayamba University", "Rajarata University"],
    "PUTTALAM": ["Wayamba University", "South Eastern University"],
    "KEGALLE": ["Sabaragamuwa University", "University of Peradeniya"],
    "RATNAPURA": ["Sabaragamuwa University"],
    "BADULLA": ["Uva Wellassa University", "Sabaragamuwa University"],
    "MONARAGALA": ["Uva Wellassa University", "Rajarata University"],
}
COURSE_PATHWAY_CATALOG = {
    "ARTS": {
        "high": [
            "Law, International Relations, Economics (highly competitive tracks)",
            "Psychology, Languages, Media and Communication (specialized tracks)",
            "Social Sciences (competitive faculties)",
        ],
        "mid": [
            "Arts and Social Sciences",
            "Education, Languages, Performing/Fine Arts",
            "Regional Studies and Development Studies",
        ],
        "safe": [
            "General Arts programs",
            "Humanities and Social Science degree pathways",
            "Applied Arts / Community Development related pathways",
        ],
    },
    "BIOLOGICAL SCIENCE": {
        "high": [
            "Medicine, Dentistry, Veterinary Science",
            "Pharmacy and competitive Health Sciences tracks",
            "Highly competitive Biological Science pathways",
        ],
        "mid": [
            "Allied Health Sciences",
            "Biological Science and Molecular/Biomedical pathways",
            "Agriculture and Life Sciences",
        ],
        "safe": [
            "General Science (Biology-related)",
            "Agriculture, Environmental and Food-related science pathways",
            "Applied Biology and regional science faculty pathways",
        ],
    },
    "BIOSYSTEMS TECHNOLOGY": {
        "high": [
            "Food Science/Technology",
            "Agricultural Technology and Biosystems-focused pathways",
            "Technology faculties with strong biosystems tracks",
        ],
        "mid": [
            "Agricultural Science and Agri-Technology",
            "Environmental and Resource Management pathways",
            "Applied Biosystems and production technology pathways",
        ],
        "safe": [
            "General Technology pathways related to biosystems",
            "Agriculture extension and applied agri-tech pathways",
            "Regional technology faculty options",
        ],
    },
    "COMMERCE": {
        "high": [
            "Accounting, Finance, and Business Economics (top tracks)",
            "Management and Commerce honors/specialized tracks",
            "Competitive Business Analytics/Quantitative business pathways",
        ],
        "mid": [
            "Business Administration",
            "Marketing, HRM, Entrepreneurship, Logistics",
            "Commerce and Management degree pathways",
        ],
        "safe": [
            "General Management pathways",
            "Commerce and Business Studies degree options",
            "Regional university management programs",
        ],
    },
    "ENGINEERING TECHNOLOGY": {
        "high": [
            "Engineering Technology (highly competitive pathways)",
            "ICT/Computing Technology tracks",
            "Advanced Technology faculty programs",
        ],
        "mid": [
            "Applied Technology and Industrial Technology",
            "Manufacturing/Construction/Production technology pathways",
            "Technology Management-related degree pathways",
        ],
        "safe": [
            "General Technology degree pathways",
            "Applied ICT and Industry-oriented technology tracks",
            "Regional technology faculty options",
        ],
    },
    "PHYSICAL SCIENCE": {
        "high": [
            "Engineering (highly competitive tracks)",
            "Computer Science/Data Science competitive tracks",
            "Physical Sciences (top science faculties)",
        ],
        "mid": [
            "Applied Sciences and Physical Science pathways",
            "Mathematics, Statistics, Physics, Chemistry pathways",
            "Science/Technology interdisciplinary options",
        ],
        "safe": [
            "General Science pathways",
            "Physical/Applied Science options in regional faculties",
            "IT and related science-oriented pathways",
        ],
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train an XGBoost model on Sri Lanka A/L 2020 data to predict "
            "stream-wise competitiveness bands and generate SHAP explanations."
        )
    )
    parser.add_argument(
        "--csv-path",
        type=str,
        default="2020_al_data_kaggle_upload_new_old_syllabi.csv",
        help="Path to dataset CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs_al",
        help="Directory to save model, plots, and reports.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=0,
        help="Optional stratified sample size for faster experiments (0 = use all rows).",
    )
    parser.add_argument("--n-estimators", type=int, default=350, help="XGBoost n_estimators.")
    parser.add_argument("--max-depth", type=int, default=6, help="XGBoost max_depth.")
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.06,
        help="XGBoost learning_rate.",
    )
    parser.add_argument(
        "--max-shap-samples",
        type=int,
        default=1200,
        help="Maximum test rows used for SHAP analysis.",
    )
    parser.add_argument(
        "--skip-shap",
        action="store_true",
        help="Skip SHAP computation (faster).",
    )
    parser.add_argument(
        "--cleaned-csv-path",
        type=str,
        default="",
        help="Optional path to export cleaned dataset CSV.",
    )
    return parser.parse_args()


def set_reproducibility(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def print_package_versions() -> None:
    print("Package versions:")
    print(f"  pandas:   {pd.__version__}")
    print(f"  numpy:    {np.__version__}")
    print(f"  sklearn:  {sklearn.__version__}")
    print(f"  xgboost:  {xgboost.__version__}")


def _to_upper_clean(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper()


def _parse_rank(series: pd.Series) -> pd.Series:
    extracted = series.astype(str).str.extract(r"(\d+)", expand=False)
    return pd.to_numeric(extracted, errors="coerce")


def _parse_month(series: pd.Series) -> pd.Series:
    clean = series.astype(str).str.strip()
    month_full = pd.to_datetime(clean, format="%B", errors="coerce").dt.month
    month_short = pd.to_datetime(clean, format="%b", errors="coerce").dt.month
    month_numeric = pd.to_numeric(clean, errors="coerce")
    return month_full.fillna(month_short).fillna(month_numeric)


def _grade_to_points(series: pd.Series) -> pd.Series:
    clean = _to_upper_clean(series)
    return clean.map(GRADE_POINTS).fillna(0).astype(float)


def _parse_cgt_score(series: pd.Series) -> pd.Series:
    clean = series.astype(str).str.strip()
    numeric_only = clean.where(clean.str.fullmatch(r"\d+"))
    return pd.to_numeric(numeric_only, errors="coerce")


def _clean_subject_name(series: pd.Series) -> pd.Series:
    clean = series.astype(str).str.strip().str.upper()
    invalid_tokens = {"", "NAN", "NONE", "-"}
    return clean.where(~clean.isin(invalid_tokens), np.nan)


def _canonicalize_subjects(df: pd.DataFrame) -> pd.DataFrame:
    sub_cols = ["sub1", "sub2", "sub3"]
    filled = df[sub_cols].fillna("")
    sorted_subjects = np.sort(filled.values.astype(str), axis=1)
    canonical = pd.DataFrame(sorted_subjects, columns=["subject_a", "subject_b", "subject_c"], index=df.index)
    canonical = canonical.replace("", np.nan)
    df["subject_a"] = canonical["subject_a"]
    df["subject_b"] = canonical["subject_b"]
    df["subject_c"] = canonical["subject_c"]
    return df


def load_and_validate_data(csv_path: str) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")

    df = pd.read_csv(path)
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    print("\n=== Raw Dataset ===")
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    return df


def clean_and_engineer_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df["stream"] = _to_upper_clean(df["stream"])
    df = df[df["stream"].isin(VALID_STREAMS)].copy()

    df["sub1"] = _clean_subject_name(df["sub1"])
    df["sub2"] = _clean_subject_name(df["sub2"])
    df["sub3"] = _clean_subject_name(df["sub3"])
    df["syllabus"] = df["syllabus"].astype(str).str.strip().str.lower()
    df["gender"] = df["gender"].astype(str).str.strip().str.lower()
    df["gender"] = df["gender"].replace({"": "unknown", "nan": "unknown"})

    df["district_rank_num"] = _parse_rank(df["district_rank"])
    df["island_rank_num"] = _parse_rank(df["island_rank"])

    df["birth_day"] = pd.to_numeric(df["birth_day"], errors="coerce")
    df["birth_month_num"] = _parse_month(df["birth_month"])
    df["birth_year"] = pd.to_numeric(df["birth_year"], errors="coerce")

    df["sub1_points"] = _grade_to_points(df["sub1_r"])
    df["sub2_points"] = _grade_to_points(df["sub2_r"])
    df["sub3_points"] = _grade_to_points(df["sub3_r"])
    df["ge_points"] = _grade_to_points(df["ge_r"])
    df["cgt_score"] = _parse_cgt_score(df["cgt_r"])

    df["al_total_points"] = df[["sub1_points", "sub2_points", "sub3_points"]].sum(axis=1)
    df["main_subject_pass_count"] = (
        (df[["sub1_points", "sub2_points", "sub3_points"]] >= 2).sum(axis=1)
    )
    df["candidate_age_2020"] = 2020 - df["birth_year"]

    df["Zscore"] = pd.to_numeric(df["Zscore"], errors="coerce")

    df = df.dropna(subset=["Zscore", "stream", "sub1", "sub2", "sub3"]).copy()
    df = df[(df["candidate_age_2020"].isna()) | ((df["candidate_age_2020"] >= 15) & (df["candidate_age_2020"] <= 45))]
    df = _canonicalize_subjects(df)

    percentile = df.groupby("stream")["Zscore"].rank(method="average", pct=True, ascending=False)
    df["zscore_percentile_in_stream"] = percentile

    def _band(pct: float) -> str:
        if pct <= 0.10:
            return "very_high"
        if pct <= 0.25:
            return "high"
        if pct <= 0.50:
            return "medium"
        return "emerging"

    df["target_band"] = df["zscore_percentile_in_stream"].apply(_band)

    print("\n=== After Cleaning ===")
    print("Shape:", df.shape)
    print("Streams:")
    print(df["stream"].value_counts())
    print("Target band distribution:")
    print(df["target_band"].value_counts(normalize=True).mul(100).round(2).astype(str) + "%")

    return df


def build_subject_options(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> dict[str, list[str]]:
    options: dict[str, list[str]] = {}
    for stream in VALID_STREAMS:
        stream_clean = cleaned_df[cleaned_df["stream"] == stream]
        subject_series = pd.concat(
            [stream_clean["sub1"], stream_clean["sub2"], stream_clean["sub3"]],
            axis=0,
        ).dropna()
        counts = subject_series.value_counts()
        if counts.empty:
            options[stream] = []
            continue

        # Remove extreme low-frequency noise so UI shows stream-relevant subjects.
        min_count = max(5, int(len(stream_clean) * 0.005))
        filtered = counts[counts >= min_count]
        if filtered.empty:
            filtered = counts.head(min(6, len(counts)))

        options[stream] = sorted([str(s).strip().upper() for s in filtered.index.tolist() if str(s).strip()])
    return options


def build_stream_quantiles(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    quant = df.groupby("stream")["Zscore"].quantile([0.50, 0.75, 0.90]).unstack()
    quant = quant.rename(columns={0.50: "q50", 0.75: "q75", 0.90: "q90"})
    return {
        stream: {k: float(v) for k, v in row.dropna().to_dict().items()}
        for stream, row in quant.iterrows()
    }


def build_band_zscore_medians(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    medians = df.groupby(["stream", "target_band"])["Zscore"].median().unstack(fill_value=np.nan)
    out: dict[str, dict[str, float]] = {}
    for stream, row in medians.iterrows():
        out[stream] = {}
        for band, value in row.to_dict().items():
            if pd.notna(value):
                out[stream][str(band)] = float(value)
    return out


def select_recommendation_tier(
    stream: str,
    zscore: float,
    stream_quantiles: dict[str, dict[str, float]],
) -> str:
    q = stream_quantiles.get(stream, {})
    q90 = q.get("q90", 1.2)
    q75 = q.get("q75", 0.6)
    if zscore >= q90:
        return "high"
    if zscore >= q75:
        return "mid"
    return "safe"


def recommend_universities(
    stream: str,
    zscore: float,
    stream_quantiles: dict[str, dict[str, float]],
    district: str | None = None,
) -> dict[str, Any]:
    stream = str(stream).strip().upper()
    tier = select_recommendation_tier(stream, zscore, stream_quantiles)
    stream_catalog = UNIVERSITY_CATALOG.get(stream, {})
    base_recommendations = list(stream_catalog.get(tier, []))
    recommendations = base_recommendations

    district_norm = str(district).strip().upper() if district else ""
    if district_norm:
        district_pref = DISTRICT_UNIVERSITY_PRIORITY.get(district_norm, [])
        all_stream_recs: list[str] = []
        for tier_key in ["high", "mid", "safe"]:
            all_stream_recs.extend(stream_catalog.get(tier_key, []))

        prioritized: list[str] = []
        for uni_keyword in district_pref:
            for rec in all_stream_recs:
                if uni_keyword.lower() in rec.lower() and rec not in prioritized:
                    prioritized.append(rec)

        merged = prioritized + [rec for rec in base_recommendations if rec not in prioritized]
        if not merged:
            merged = base_recommendations

        # Keep UI concise.
        recommendations = merged[:3]

    course_suggestions = COURSE_PATHWAY_CATALOG.get(stream, {}).get(tier, [])

    return {
        "tier": tier,
        "recommendations": recommendations,
        "courses": course_suggestions,
        "district": district_norm,
    }


def prepare_model_inputs(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    categorical_cols = ["stream", "subject_a", "subject_b", "subject_c", "syllabus", "gender"]
    numeric_cols = [
        "sub1_points",
        "sub2_points",
        "sub3_points",
        "ge_points",
        "cgt_score",
        "al_total_points",
        "main_subject_pass_count",
        "birth_day",
        "birth_month_num",
        "birth_year",
        "candidate_age_2020",
    ]

    feature_cols = categorical_cols + numeric_cols
    x = df[feature_cols].copy()
    y = df["target_band"].astype(str).copy()
    return x, y, categorical_cols, numeric_cols


def stratified_sample(df: pd.DataFrame, sample_size: int, seed: int) -> pd.DataFrame:
    if sample_size <= 0 or sample_size >= len(df):
        return df
    # Stratify jointly by stream and target band.
    strata = (df["stream"].astype(str) + "__" + df["target_band"].astype(str)).rename("strata")
    sampled_df, _ = train_test_split(
        df,
        train_size=sample_size,
        random_state=seed,
        stratify=strata,
    )
    return sampled_df.reset_index(drop=True)


def evaluate_model(
    name: str,
    model: Any,
    x_data: Any,
    y_true_enc: np.ndarray,
    label_encoder: LabelEncoder,
) -> dict[str, float]:
    proba = model.predict_proba(x_data)
    pred_enc = np.argmax(proba, axis=1)

    acc = accuracy_score(y_true_enc, pred_enc)
    macro_f1 = f1_score(y_true_enc, pred_enc, average="macro")

    n_classes = len(label_encoder.classes_)
    top2 = np.nan
    if n_classes >= 2:
        k = min(2, n_classes)
        top2 = top_k_accuracy_score(y_true_enc, proba, k=k, labels=np.arange(n_classes))

    return {
        "Model": name,
        "Accuracy": float(acc),
        "Macro_F1": float(macro_f1),
        "Top2_Accuracy": float(top2),
    }


def run_shap_analysis(
    model: XGBClassifier,
    transformed_test: Any,
    feature_names: np.ndarray,
    output_dir: str,
    seed: int,
    max_shap_samples: int,
) -> pd.DataFrame:
    import shap

    if transformed_test.shape[0] == 0:
        raise ValueError("No test rows available for SHAP analysis.")

    sample_size = min(max_shap_samples, transformed_test.shape[0])
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(transformed_test.shape[0], size=sample_size, replace=False)

    x_sample = transformed_test[sample_idx]
    if sparse.issparse(x_sample):
        x_sample_for_shap = x_sample.toarray()
    else:
        x_sample_for_shap = np.asarray(x_sample)

    explainer = shap.TreeExplainer(model)
    shap_values_raw = explainer.shap_values(x_sample_for_shap)

    if isinstance(shap_values_raw, list):
        # list[class] of (n_samples, n_features)
        shap_stack = np.stack([np.asarray(v) for v in shap_values_raw], axis=0)
        mean_abs = np.mean(np.abs(shap_stack), axis=(0, 1))
    else:
        arr = np.asarray(shap_values_raw)
        if arr.ndim == 3:
            # Either (n_samples, n_features, n_classes) or (n_classes, n_samples, n_features)
            if arr.shape[0] == x_sample_for_shap.shape[0]:
                mean_abs = np.mean(np.abs(arr), axis=(0, 2))
            else:
                mean_abs = np.mean(np.abs(arr), axis=(0, 1))
        else:
            mean_abs = np.mean(np.abs(arr), axis=0)

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs,
        }
    ).sort_values("mean_abs_shap", ascending=False)

    top_plot = importance_df.head(20).sort_values("mean_abs_shap", ascending=True)
    plt.figure(figsize=(10, 7))
    plt.barh(top_plot["feature"], top_plot["mean_abs_shap"])
    plt.xlabel("Mean |SHAP value|")
    plt.title("Top 20 SHAP Features - A/L Competitiveness Model")
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "shap_feature_importance.png")
    plt.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.close()

    csv_path = os.path.join(output_dir, "shap_feature_importance.csv")
    importance_df.to_csv(csv_path, index=False)

    lines = [
        "SHAP Interpretation (A/L Competitiveness)",
        "=" * 44,
        "Top influential features:",
    ]
    for _, row in importance_df.head(12).iterrows():
        lines.append(f"- {row['feature']}: mean(|SHAP|)={row['mean_abs_shap']:.6f}")
    lines.extend(
        [
            "",
            "Interpretation notes:",
            "- Subject grade points and their aggregate strongly influence predicted competitiveness.",
            "- Stream-specific subject choices contribute to competitiveness separation.",
            "- General English and CGT signals provide additional support, especially in border cases.",
        ]
    )
    txt_path = os.path.join(output_dir, "shap_interpretation.txt")
    with open(txt_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

    print(f"Saved SHAP feature importance plot: {plot_path}")
    print(f"Saved SHAP feature importance table: {csv_path}")
    print(f"Saved SHAP interpretation: {txt_path}")

    return importance_df


def build_inference_row(user_input: dict[str, Any]) -> pd.DataFrame:
    grade_map_ui = {"A": "A", "B": "B", "C": "C", "S": "S", "F": "F", "Absent": "ABSENT", "Withheld": "WITHHELD"}

    stream = str(user_input.get("stream", "")).strip().upper()
    sub1 = str(user_input.get("sub1", "")).strip().upper()
    sub2 = str(user_input.get("sub2", "")).strip().upper()
    sub3 = str(user_input.get("sub3", "")).strip().upper()
    subjects = sorted([sub1, sub2, sub3])

    sub1_grade = grade_map_ui.get(str(user_input.get("sub1_r", "S")).strip(), "S")
    sub2_grade = grade_map_ui.get(str(user_input.get("sub2_r", "S")).strip(), "S")
    sub3_grade = grade_map_ui.get(str(user_input.get("sub3_r", "S")).strip(), "S")
    ge_grade = grade_map_ui.get(str(user_input.get("ge_r", "S")).strip(), "S")

    cgt_score_raw = user_input.get("cgt_score", np.nan)
    cgt_score = pd.to_numeric(cgt_score_raw, errors="coerce")

    birth_day = pd.to_numeric(user_input.get("birth_day", np.nan), errors="coerce")
    birth_month_num = pd.to_numeric(user_input.get("birth_month_num", np.nan), errors="coerce")
    birth_year = pd.to_numeric(user_input.get("birth_year", np.nan), errors="coerce")

    sub1_points = float(GRADE_POINTS.get(sub1_grade, 0))
    sub2_points = float(GRADE_POINTS.get(sub2_grade, 0))
    sub3_points = float(GRADE_POINTS.get(sub3_grade, 0))
    ge_points = float(GRADE_POINTS.get(ge_grade, 0))

    row = {
        "stream": stream,
        "subject_a": subjects[0],
        "subject_b": subjects[1],
        "subject_c": subjects[2],
        "syllabus": str(user_input.get("syllabus", "new")).strip().lower(),
        "gender": str(user_input.get("gender", "unknown")).strip().lower() or "unknown",
        "sub1_points": sub1_points,
        "sub2_points": sub2_points,
        "sub3_points": sub3_points,
        "ge_points": ge_points,
        "cgt_score": cgt_score,
        "al_total_points": sub1_points + sub2_points + sub3_points,
        "main_subject_pass_count": float(sum(v >= 2 for v in [sub1_points, sub2_points, sub3_points])),
        "birth_day": birth_day,
        "birth_month_num": birth_month_num,
        "birth_year": birth_year,
        "candidate_age_2020": 2020 - birth_year if pd.notna(birth_year) else np.nan,
    }

    return pd.DataFrame([row])


def train_and_save(
    csv_path: str,
    output_dir: str,
    seed: int = 42,
    sample_size: int = 0,
    n_estimators: int = 350,
    max_depth: int = 6,
    learning_rate: float = 0.06,
    max_shap_samples: int = 1200,
    run_shap: bool = True,
    cleaned_csv_path: str = "",
) -> dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    set_reproducibility(seed)

    raw_df = load_and_validate_data(csv_path)
    cleaned_df = clean_and_engineer_data(raw_df)
    sampled_df = stratified_sample(cleaned_df, sample_size=sample_size, seed=seed)

    print("\n=== Modeling Dataset ===")
    print("Shape used for modeling:", sampled_df.shape)

    x, y, categorical_cols, numeric_cols = prepare_model_inputs(sampled_df)
    strata = sampled_df["stream"].astype(str) + "__" + sampled_df["target_band"].astype(str)

    x_train_val, x_test, y_train_val, y_test, strata_train_val, _strata_test = train_test_split(
        x,
        y,
        strata,
        test_size=0.2,
        random_state=seed,
        stratify=strata,
    )

    x_train, x_val, y_train, y_val, _strata_train, _strata_val = train_test_split(
        x_train_val,
        y_train_val,
        strata_train_val,
        test_size=0.25,
        random_state=seed,
        stratify=strata_train_val,
    )

    print("\n=== Split Summary ===")
    print("Train:", x_train.shape, "Validation:", x_val.shape, "Test:", x_test.shape)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "onehot",
                        OneHotEncoder(handle_unknown="ignore", min_frequency=20),
                    ),
                ]),
                categorical_cols,
            ),
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                ]),
                numeric_cols,
            ),
        ]
    )

    x_train_t = preprocessor.fit_transform(x_train)
    x_val_t = preprocessor.transform(x_val)
    x_test_t = preprocessor.transform(x_test)

    label_encoder = LabelEncoder()
    y_train_enc = label_encoder.fit_transform(y_train)
    y_val_enc = label_encoder.transform(y_val)
    y_test_enc = label_encoder.transform(y_test)

    print("\n=== Baseline Models ===")
    dummy = DummyClassifier(strategy="most_frequent", random_state=seed)
    dummy.fit(x_train_t, y_train_enc)

    logistic = LogisticRegression(
        max_iter=3000,
        solver="lbfgs",
        random_state=seed,
    )
    logistic.fit(x_train_t, y_train_enc)

    print("\n=== XGBoost Training ===")
    xgb_model = XGBClassifier(
        objective="multi:softprob",
        num_class=len(label_encoder.classes_),
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.9,
        colsample_bytree=0.8,
        min_child_weight=2,
        reg_lambda=1.5,
        random_state=seed,
        n_jobs=-1,
        tree_method="hist",
        eval_metric="mlogloss",
        early_stopping_rounds=30,
    )
    xgb_model.fit(x_train_t, y_train_enc, eval_set=[(x_val_t, y_val_enc)], verbose=False)

    comparison_rows = [
        evaluate_model("DummyMostFrequent", dummy, x_test_t, y_test_enc, label_encoder),
        evaluate_model("LogisticRegression", logistic, x_test_t, y_test_enc, label_encoder),
        evaluate_model("XGBoost", xgb_model, x_test_t, y_test_enc, label_encoder),
    ]
    comparison_df = pd.DataFrame(comparison_rows).sort_values("Macro_F1", ascending=False)
    comparison_path = os.path.join(output_dir, "model_comparison.csv")
    comparison_df.to_csv(comparison_path, index=False)

    print("\n=== Evaluation (Test Set) ===")
    print(comparison_df.to_string(index=False))
    print(f"Saved model comparison: {comparison_path}")

    xgb_test_proba = xgb_model.predict_proba(x_test_t)
    xgb_test_pred = np.argmax(xgb_test_proba, axis=1)

    cm = confusion_matrix(y_test_enc, xgb_test_pred, labels=np.arange(len(label_encoder.classes_)))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
    fig, ax = plt.subplots(figsize=(8, 7))
    disp.plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=20)
    plt.title("Confusion Matrix - XGBoost (A/L Competitiveness Bands)")
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrix: {cm_path}")

    report = classification_report(
        y_test_enc,
        xgb_test_pred,
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report).T
    report_path = os.path.join(output_dir, "classification_report.csv")
    report_df.to_csv(report_path)
    print(f"Saved classification report: {report_path}")

    feature_names = preprocessor.get_feature_names_out()
    importance_df = pd.DataFrame(columns=["feature", "mean_abs_shap"])
    if run_shap:
        print("\n=== SHAP Explainability ===")
        importance_df = run_shap_analysis(
            model=xgb_model,
            transformed_test=x_test_t,
            feature_names=feature_names,
            output_dir=output_dir,
            seed=seed,
            max_shap_samples=max_shap_samples,
        )
    else:
        print("\nSHAP skipped by configuration.")

    stream_quantiles = build_stream_quantiles(cleaned_df)
    band_zscore_medians = build_band_zscore_medians(cleaned_df)
    subject_options = build_subject_options(raw_df, cleaned_df)

    processed_cols = [
        "stream",
        "subject_a",
        "subject_b",
        "subject_c",
        "sub1",
        "sub2",
        "sub3",
        "sub1_points",
        "sub2_points",
        "sub3_points",
        "ge_points",
        "cgt_score",
        "al_total_points",
        "main_subject_pass_count",
        "candidate_age_2020",
        "Zscore",
        "target_band",
    ]
    processed_path = os.path.join(output_dir, "processed_dataset.csv")
    cleaned_df[processed_cols].to_csv(processed_path, index=False)
    print(f"Saved processed dataset: {processed_path}")

    cleaned_export_path = cleaned_csv_path.strip() if cleaned_csv_path else os.path.join(output_dir, "cleaned_al_dataset.csv")
    cleaned_df.to_csv(cleaned_export_path, index=False)
    print(f"Saved cleaned dataset: {cleaned_export_path}")

    artifact = {
        "model": xgb_model,
        "preprocessor": preprocessor,
        "label_encoder": label_encoder,
        "feature_names": feature_names.tolist(),
        "categorical_columns": categorical_cols,
        "numeric_columns": numeric_cols,
        "stream_quantiles": stream_quantiles,
        "band_zscore_medians": band_zscore_medians,
        "subject_options": subject_options,
        "band_display": BAND_DISPLAY,
    }

    model_path = os.path.join(output_dir, "model.joblib")
    joblib.dump(artifact, model_path)
    print(f"Saved model artifact: {model_path}")

    print("\n=== Conclusion ===")
  
    print("- Model predicts stream-wise competitiveness bands using exam results and profile fields.")
    if run_shap and not importance_df.empty:
        top5 = importance_df["feature"].head(5).tolist()
        print("- Top SHAP features:", ", ".join(top5))
    print(
        "- University suggestions are generated from stream + predicted/known Z-score bands "
        "(guidance only; always verify current UGC handbook)."
    )

    return artifact


def clean_dataset_only(csv_path: str, output_path: str) -> str:
    raw_df = load_and_validate_data(csv_path)
    cleaned_df = clean_and_engineer_data(raw_df)
    cleaned_df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    args = parse_args()
    print_package_versions()
    train_and_save(
        csv_path=args.csv_path,
        output_dir=args.output_dir,
        seed=args.seed,
        sample_size=args.sample_size,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        max_shap_samples=args.max_shap_samples,
        run_shap=not args.skip_shap,
        cleaned_csv_path=args.cleaned_csv_path,
    )


if __name__ == "__main__":
    main()
