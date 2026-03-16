"""Streamlit UI for healthcare risk prediction and disease-wise interpretation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier

from src.explain.disease_risk import assess_disease_risks

FEATURES = [
    "age",
    "systolic_bp",
    "diastolic_bp",
    "heart_rate",
    "glucose",
    "creatinine",
    "wbc",
    "spo2",
    "respiratory_rate",
    "temperature",
]
TARGET = "target"
DISEASE_PREFIX = "disease_"
NAME_COL = "name"


def to_risk_level(prob: float) -> str:
    if prob >= 0.7:
        return "High"
    if prob >= 0.4:
        return "Medium"
    return "Low"


def validate_input(df: pd.DataFrame) -> tuple[pd.DataFrame, bool, list[str]]:
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    has_target = TARGET in df.columns
    disease_cols = [c for c in df.columns if c.startswith(DISEASE_PREFIX)]
    numeric_cols = FEATURES + ([TARGET] if has_target else []) + disease_cols
    clean = df[numeric_cols].copy()

    for col in numeric_cols:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")

    if clean.isnull().any().any():
        raise ValueError("Input contains missing or non-numeric values in required columns.")

    if has_target and not set(clean[TARGET].unique()).issubset({0, 1}):
        raise ValueError("target must contain only binary values: 0 or 1.")

    for col in disease_cols:
        if not set(clean[col].unique()).issubset({0, 1}):
            raise ValueError(f"{col} must contain only binary values: 0 or 1.")

    if NAME_COL in df.columns:
        clean[NAME_COL] = df[NAME_COL].fillna("").astype(str).str.strip()
    else:
        clean[NAME_COL] = ""

    return clean, has_target, disease_cols


def train_best_model(df: pd.DataFrame) -> tuple[Any, dict[str, float]]:
    X = df[FEATURES]
    y = df[TARGET]

    class_counts = y.value_counts()
    if len(class_counts) < 2 or class_counts.min() < 2:
        raise ValueError(
            "Supervised risk training requires at least 2 target classes with >=2 samples each."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    candidates = {
        "logreg": LogisticRegression(max_iter=1200, random_state=42),
        "rf": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=-1
        ),
    }

    best_name = "logreg"
    best_auc = -1.0
    best_model: Any = None
    stats = {}

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:, 1]
        auc = float(roc_auc_score(y_test, prob))
        auprc = float(average_precision_score(y_test, prob))
        stats[name] = {"auroc": auc, "auprc": auprc}
        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_model = model

    return best_model, {"best_model": best_name, "best_auroc": best_auc, "all": stats}


def train_disease_model(df: pd.DataFrame, disease_cols: list[str]) -> MultiOutputClassifier:
    X = df[FEATURES]
    y = df[disease_cols]
    model = MultiOutputClassifier(
        RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=2, random_state=42, n_jobs=-1
        )
    )
    model.fit(X, y)
    return model


def risk_proxy_without_target(df: pd.DataFrame) -> np.ndarray:
    # Heuristic proxy when uploaded data has no target for model training.
    z = (
        -4.2
        + 0.03 * df["age"].to_numpy()
        + 0.02 * (df["systolic_bp"].to_numpy() - 120)
        + 0.025 * (df["heart_rate"].to_numpy() - 80)
        + 0.012 * (df["glucose"].to_numpy() - 100)
        + 0.8 * (df["creatinine"].to_numpy() - 1.0)
        + 0.14 * (df["wbc"].to_numpy() - 7.0)
        - 0.08 * (df["spo2"].to_numpy() - 95)
        + 0.10 * (df["respiratory_rate"].to_numpy() - 18)
        + 0.9 * (df["temperature"].to_numpy() - 37.0)
    )
    return 1.0 / (1.0 + np.exp(-z))


def summarize_assessment(disease_assessment: list[dict[str, Any]]) -> dict[str, str]:
    scored = sorted(disease_assessment, key=lambda d: int(d.get("risk_score", 0)), reverse=True)
    primary = scored[0] if scored else None
    if primary is None:
        return {
            "primary_condition": "No major trigger",
            "possible_disease_risk": "No major disease risk trigger",
            "risk_drivers": "No strong abnormal feature trigger",
        }

    highs = [d for d in disease_assessment if d.get("risk_level") == "High"]
    meds = [d for d in disease_assessment if d.get("risk_level") == "Medium"]
    if highs:
        possible = "; ".join([d["disease"] for d in highs])
    elif meds:
        possible = "; ".join([d["disease"] for d in meds])
    else:
        possible = "No major disease risk trigger"

    reasons = primary.get("reasons", [])
    reason_text = "; ".join(reasons) if reasons else "No strong abnormal feature trigger"
    return {
        "primary_condition": str(primary.get("disease", "No major trigger")),
        "possible_disease_risk": possible,
        "risk_drivers": reason_text,
    }


def _pretty_disease_name(col: str) -> str:
    return col.replace(DISEASE_PREFIX, "").replace("_", " ").title()


def summarize_model_disease_probs(prob_map: dict[str, float]) -> dict[str, str]:
    ranked = sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True)
    top_name, top_prob = ranked[0]
    primary = f"{top_name} ({top_prob:.2f})" if top_prob >= 0.4 else "No strong disease signal"

    high = [f"{name} ({p:.2f})" for name, p in ranked if p >= 0.6]
    med = [f"{name} ({p:.2f})" for name, p in ranked if 0.4 <= p < 0.6]
    if high:
        possible = "; ".join(high)
    elif med:
        possible = "; ".join(med)
    else:
        possible = "No major disease risk trigger from learned model"

    return {
        "primary_condition": primary,
        "possible_disease_risk": possible,
    }


def build_results(df: pd.DataFrame, has_target: bool, disease_cols: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    meta: dict[str, Any] = {"mode": "with_target" if has_target else "without_target"}

    if has_target:
        try:
            model, model_meta = train_best_model(df)
            probs = model.predict_proba(df[FEATURES])[:, 1]
            meta.update(model_meta)
            meta["risk_prediction_mode"] = "learned_supervised_from_target"
        except ValueError as exc:
            probs = risk_proxy_without_target(df)
            meta.update(
                {
                    "best_model": "risk_proxy_formula",
                    "best_auroc": None,
                    "all": {},
                    "risk_prediction_mode": "fallback_proxy_insufficient_target_classes",
                    "risk_prediction_note": str(exc),
                }
            )
    else:
        probs = risk_proxy_without_target(df)
        meta.update(
            {
                "best_model": "risk_proxy_formula",
                "best_auroc": None,
                "all": {},
                "risk_prediction_mode": "proxy_no_target_provided",
            }
        )

    out = df[FEATURES].copy()
    out[NAME_COL] = df[NAME_COL] if NAME_COL in df.columns else ""
    out["predicted_risk_probability"] = np.round(probs, 4)
    out["predicted_risk_level"] = out["predicted_risk_probability"].apply(to_risk_level)

    disease_labels: list[str] = []
    primary_conditions: list[str] = []
    risk_drivers: list[str] = []

    if disease_cols:
        disease_model = train_disease_model(df, disease_cols)
        probs_list = disease_model.predict_proba(df[FEATURES])

        disease_prob_cols: dict[str, np.ndarray] = {}
        for i, col in enumerate(disease_cols):
            arr = probs_list[i]
            if arr.shape[1] >= 2:
                p = arr[:, 1]
            else:
                cls = int(disease_model.estimators_[i].classes_[0])
                p = np.ones(arr.shape[0]) if cls == 1 else np.zeros(arr.shape[0])
            pretty = _pretty_disease_name(col)
            disease_prob_cols[pretty] = p
            out[f"prob_{pretty.lower().replace(' ', '_')}"] = np.round(p, 4)

        for row_idx, (_, row) in enumerate(out.iterrows()):
            assessment = assess_disease_risks(row)
            rule_summary = summarize_assessment(assessment)
            prob_map = {name: float(vals[row_idx]) for name, vals in disease_prob_cols.items()}
            learned_summary = summarize_model_disease_probs(prob_map)
            primary_conditions.append(learned_summary["primary_condition"])
            disease_labels.append(learned_summary["possible_disease_risk"])
            risk_drivers.append(rule_summary["risk_drivers"])
        meta["disease_prediction_mode"] = "learned_from_labeled_disease_columns"
    else:
        for _, row in out.iterrows():
            assessment = assess_disease_risks(row)
            summary = summarize_assessment(assessment)
            disease_labels.append(summary["possible_disease_risk"])
            primary_conditions.append(summary["primary_condition"])
            risk_drivers.append(summary["risk_drivers"])
        meta["disease_prediction_mode"] = "rule_based_fallback_no_disease_labels"

    out["primary_condition"] = primary_conditions
    out["possible_disease_risk"] = disease_labels
    out["risk_drivers"] = risk_drivers

    if has_target:
        out[TARGET] = df[TARGET].astype(int)

    ordered = [
        NAME_COL,
        "predicted_risk_probability",
        "predicted_risk_level",
        "primary_condition",
        "possible_disease_risk",
        "risk_drivers",
    ] + FEATURES + ([TARGET] if has_target else [])
    extra_prob_cols = [c for c in out.columns if c.startswith("prob_")]
    out = out[ordered + extra_prob_cols]

    return out, meta


def main() -> None:
    st.set_page_config(page_title="Healthcare Risk Studio", page_icon="🩺", layout="wide")
    st.markdown(
        """
        <style>
            .main { background: linear-gradient(130deg, #f4fbf8 0%, #eaf3ff 100%); }
            .block-container { padding-top: 1rem; padding-bottom: 2rem; }
            h1, h2, h3 { color: #0f3d57; }
            .stMetric { background-color: #ffffffb8; border-radius: 12px; padding: 8px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Healthcare Risk Studio")
    st.caption(
        "Upload patient CSV and get overall risk probability, risk level, and disease-wise interpretation."
    )

    with st.sidebar:
        st.header("Input")
        uploaded = st.file_uploader("Upload CSV file", type=["csv"])
        st.markdown("Required columns:")
        st.code(", ".join(FEATURES) + " (+ optional target)", language="text")
        st.markdown("Optional metadata column:")
        st.code("name (can be blank)", language="text")
        st.markdown("Optional disease labels for learned disease prediction:")
        st.code("disease_hypertension, disease_diabetes, disease_kidney, ...", language="text")

    if uploaded is None:
        st.info("Upload a CSV file to start prediction.")
        return

    try:
        raw_df = pd.read_csv(uploaded)
        clean_df, has_target, disease_cols = validate_input(raw_df)
    except Exception as exc:
        st.error(f"Input error: {exc}")
        return

    st.subheader("Input Preview")
    st.dataframe(clean_df.head(10), use_container_width=True)

    results, meta = build_results(clean_df, has_target=has_target, disease_cols=disease_cols)

    c1, c2, c3 = st.columns(3)
    c1.metric("Patients", f"{len(results)}")
    c2.metric("Input Mode", "Labeled (with target)" if has_target else "Unlabeled (no target)")
    c3.metric("Prediction Engine", str(meta["best_model"]))
    st.caption(f"Risk prediction mode: {meta.get('risk_prediction_mode', 'unknown')}")
    st.caption(f"Disease prediction mode: {meta.get('disease_prediction_mode', 'unknown')}")
    if meta.get("risk_prediction_note"):
        st.warning(meta["risk_prediction_note"])

    if has_target and meta["best_auroc"] is not None:
        st.success(f"Best model AUROC on holdout split: {meta['best_auroc']:.3f}")

    st.subheader("Prediction Results")
    st.dataframe(results, use_container_width=True)

    st.subheader("Risk Level Distribution")
    dist = results["predicted_risk_level"].value_counts().rename_axis("risk_level").reset_index(name="count")
    st.bar_chart(dist.set_index("risk_level"))

    csv_bytes = results.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Results CSV",
        data=csv_bytes,
        file_name="patient_risk_predictions.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
