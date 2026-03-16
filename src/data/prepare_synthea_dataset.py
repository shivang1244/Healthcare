"""Prepare model-ready dataset from Synthea CSV export."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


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

OBS_MAP = {
    "Systolic Blood Pressure": "systolic_bp",
    "Diastolic Blood Pressure": "diastolic_bp",
    "Heart rate": "heart_rate",
    "Glucose": "glucose",
    "Creatinine": "creatinine",
    "Leukocytes [#/volume] in Blood by Automated count": "wbc",
    "WBC Auto (Bld) [#/Vol]": "wbc",
    "Respiratory rate": "respiratory_rate",
    "Oxygen saturation in Arterial blood": "spo2",
    "Body temperature": "temperature",
}


def _has_any(text: str, keywords: list[str]) -> int:
    t = text.lower()
    return int(any(k in t for k in keywords))


def build_dataset(synthea_csv_dir: Path) -> pd.DataFrame:
    patients_path = synthea_csv_dir / "patients.csv"
    observations_path = synthea_csv_dir / "observations.csv"
    conditions_path = synthea_csv_dir / "conditions.csv"

    if not patients_path.exists() or not observations_path.exists() or not conditions_path.exists():
        raise FileNotFoundError("Missing one or more required Synthea files: patients.csv, observations.csv, conditions.csv")

    patients = pd.read_csv(patients_path, usecols=["Id", "BIRTHDATE"])
    patients = patients.rename(columns={"Id": "PATIENT"})
    patients["BIRTHDATE"] = pd.to_datetime(patients["BIRTHDATE"], errors="coerce")

    ref_date = pd.Timestamp("2020-01-01")
    patients["age"] = ((ref_date - patients["BIRTHDATE"]).dt.days / 365.25).clip(lower=0).fillna(0)
    patients = patients[["PATIENT", "age"]]

    obs = pd.read_csv(observations_path, usecols=["DATE", "PATIENT", "DESCRIPTION", "VALUE"])
    obs = obs[obs["DESCRIPTION"].isin(OBS_MAP.keys())].copy()
    obs["feature"] = obs["DESCRIPTION"].map(OBS_MAP)
    obs["DATE"] = pd.to_datetime(obs["DATE"], errors="coerce")
    obs["VALUE"] = pd.to_numeric(obs["VALUE"], errors="coerce")
    obs = obs.dropna(subset=["DATE", "VALUE", "feature"])

    obs = obs.sort_values("DATE").groupby(["PATIENT", "feature"], as_index=False).tail(1)
    feature_df = obs.pivot_table(index="PATIENT", columns="feature", values="VALUE", aggfunc="last").reset_index()

    cond = pd.read_csv(conditions_path, usecols=["PATIENT", "DESCRIPTION"])
    cond["DESCRIPTION"] = cond["DESCRIPTION"].fillna("").astype(str)
    cond_text = cond.groupby("PATIENT")["DESCRIPTION"].apply(lambda s: " | ".join(set([x.lower() for x in s]))).reset_index()

    cond_text["disease_hypertension"] = cond_text["DESCRIPTION"].apply(
        lambda t: _has_any(t, ["hypertension", "hypertensive"])
    )
    cond_text["disease_diabetes"] = cond_text["DESCRIPTION"].apply(
        lambda t: _has_any(t, ["diabetes"])
    )
    cond_text["disease_kidney"] = cond_text["DESCRIPTION"].apply(
        lambda t: _has_any(t, ["kidney", "renal"])
    )
    cond_text["disease_respiratory"] = cond_text["DESCRIPTION"].apply(
        lambda t: _has_any(t, ["asthma", "copd", "respiratory", "pneumonia", "bronch"])
    )
    cond_text["disease_infection"] = cond_text["DESCRIPTION"].apply(
        lambda t: _has_any(t, ["infection", "sepsis", "influenza", "pneumonia"])
    )
    cond_text = cond_text.drop(columns=["DESCRIPTION"])

    df = patients.merge(feature_df, on="PATIENT", how="left").merge(cond_text, on="PATIENT", how="left")

    for col in FEATURES:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    disease_cols = [
        "disease_hypertension",
        "disease_diabetes",
        "disease_kidney",
        "disease_respiratory",
        "disease_infection",
    ]
    for col in disease_cols:
        if col not in df.columns:
            df[col] = 0
        df[col] = df[col].fillna(0).astype(int)

    # Derived weakness/hypotension label from physiology.
    df["disease_hypotension_weakness"] = (
        (df["systolic_bp"] < 90) | (df["diastolic_bp"] < 60) | ((df["systolic_bp"] < 100) & (df["heart_rate"] > 100))
    ).astype(int)

    severe_signal = (
        (df["systolic_bp"] >= 160)
        | (df["glucose"] >= 180)
        | (df["creatinine"] >= 1.8)
        | (df["temperature"] >= 38.5)
        | (df["wbc"] >= 12.0)
    )
    chronic_burden = df[disease_cols + ["disease_hypotension_weakness"]].sum(axis=1) >= 2
    df["target"] = (chronic_burden | severe_signal).astype(int)
    df["name"] = ""

    out_cols = ["name"] + FEATURES + ["target"] + disease_cols + ["disease_hypotension_weakness"]
    return df[out_cols].copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthea-csv-dir", default="data/synthea_sample/unzipped/csv")
    parser.add_argument("--out", default="data/synthea_large_model_input.csv")
    args = parser.parse_args()

    synthea_dir = Path(args.synthea_csv_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    final_df = build_dataset(synthea_dir)
    final_df.to_csv(out_path, index=False)
    print(f"Wrote {len(final_df)} rows to {out_path}")


if __name__ == "__main__":
    main()
