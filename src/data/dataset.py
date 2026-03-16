"""Data utilities for healthcare prediction project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class DataSplits:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def generate_synthetic_ehr(n_samples: int, seed: int) -> pd.DataFrame:
    """Generate a synthetic tabular EHR-like dataset for rapid prototyping."""
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 90, size=n_samples)
    systolic_bp = rng.normal(125, 18, n_samples).clip(80, 220)
    diastolic_bp = rng.normal(78, 12, n_samples).clip(45, 140)
    heart_rate = rng.normal(86, 16, n_samples).clip(40, 180)
    glucose = rng.normal(118, 35, n_samples).clip(55, 350)
    creatinine = rng.normal(1.1, 0.45, n_samples).clip(0.3, 6.0)
    wbc = rng.normal(8.0, 3.0, n_samples).clip(1.0, 35.0)
    spo2 = rng.normal(96, 3.5, n_samples).clip(70, 100)
    respiratory_rate = rng.normal(19, 5, n_samples).clip(8, 45)
    temperature = rng.normal(37.0, 0.8, n_samples).clip(34.0, 41.5)

    risk_logit = (
        -4.2
        + 0.03 * age
        + 0.02 * (systolic_bp - 120)
        + 0.025 * (heart_rate - 80)
        + 0.012 * (glucose - 100)
        + 0.8 * (creatinine - 1.0)
        + 0.14 * (wbc - 7.0)
        - 0.08 * (spo2 - 95)
        + 0.10 * (respiratory_rate - 18)
        + 0.9 * (temperature - 37.0)
    )

    probs = 1.0 / (1.0 + np.exp(-risk_logit))
    target = rng.binomial(1, probs)

    return pd.DataFrame(
        {
            "age": age,
            "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp,
            "heart_rate": heart_rate,
            "glucose": glucose,
            "creatinine": creatinine,
            "wbc": wbc,
            "spo2": spo2,
            "respiratory_rate": respiratory_rate,
            "temperature": temperature,
            "target": target,
        }
    )


def split_data(
    df: pd.DataFrame,
    features: list[str],
    target_col: str,
    test_size: float,
    val_size: float,
    seed: int,
) -> DataSplits:
    X = df[features].copy()
    y = df[target_col].copy()

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    adjusted_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=adjusted_val_size,
        random_state=seed,
        stratify=y_train_val,
    )

    return DataSplits(X_train, X_val, X_test, y_train, y_val, y_test)


def load_input_data(cfg: dict) -> pd.DataFrame:
    """Load project dataset from synthetic generator or CSV path."""
    mode = str(cfg["data"].get("mode", "synthetic")).lower()
    features = list(cfg["model"]["features"])
    target_col = str(cfg["model"]["target_column"])
    required_cols = features + [target_col]

    if mode == "synthetic":
        n_samples = int(cfg["data"]["n_samples"])
        seed = int(cfg["run"]["seed"])
        return generate_synthetic_ehr(n_samples=n_samples, seed=seed)

    if mode == "csv":
        csv_path = cfg["data"].get("path")
        if not csv_path:
            raise ValueError("data.path is required when data.mode is 'csv'.")

        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV input file not found: {path}")

        df = pd.read_csv(path)
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns in CSV: {missing}")

        df = df[required_cols].copy()
        for col in required_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        if df[required_cols].isnull().any().any():
            raise ValueError("CSV contains non-numeric or missing values in required columns.")

        if not set(df[target_col].unique()).issubset({0, 1}):
            raise ValueError("Target column must contain binary values 0 or 1.")

        return df

    raise ValueError("Unsupported data.mode. Use 'synthetic' or 'csv'.")
