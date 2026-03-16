"""Explanation generation entrypoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

from src.data.dataset import load_input_data, split_data
from src.explain.disease_risk import assess_disease_risks
from src.explain.reliability import explanation_reliability


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def top_features_from_global(model, X_val: pd.DataFrame, y_val: pd.Series, top_k: int) -> list[dict]:
    perm = permutation_importance(model, X_val, y_val, n_repeats=10, random_state=42, n_jobs=-1)
    order = np.argsort(perm.importances_mean)[::-1][:top_k]

    out = []
    for idx in order:
        out.append(
            {
                "feature": X_val.columns[idx],
                "importance_mean": float(perm.importances_mean[idx]),
                "importance_std": float(perm.importances_std[idx]),
            }
        )
    return out


def local_explanation_from_importance(model, x_row: pd.Series, top_k: int) -> list[dict]:
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    else:
        imp = np.ones(len(x_row)) / len(x_row)

    vals = np.abs(imp * x_row.to_numpy(dtype=float))
    order = np.argsort(vals)[::-1][:top_k]

    return [
        {
            "feature": x_row.index[i],
            "contribution_proxy": float(vals[i]),
            "value": float(x_row.iloc[i]),
        }
        for i in order
    ]


def simple_counterfactual(x_row: pd.Series, local_top: list[dict]) -> dict:
    """Create a simple actionable suggestion based on top risky factors."""
    normal_ranges = {
        "glucose": (70.0, 140.0),
        "heart_rate": (60.0, 100.0),
        "respiratory_rate": (12.0, 20.0),
        "temperature": (36.5, 37.5),
        "wbc": (4.0, 11.0),
        "spo2": (94.0, 100.0),
        "systolic_bp": (90.0, 140.0),
    }

    suggestions = []
    for item in local_top[:3]:
        f = item["feature"]
        v = item["value"]
        if f not in normal_ranges:
            continue

        low, high = normal_ranges[f]
        if v < low:
            suggestions.append(
                {
                    "feature": f,
                    "direction": "increase",
                    "current_value": v,
                    "target_range": [low, high],
                }
            )
        elif v > high:
            suggestions.append(
                {
                    "feature": f,
                    "direction": "decrease",
                    "current_value": v,
                    "target_range": [low, high],
                }
            )

    return {"suggestions": suggestions}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["run"]["seed"])

    df = load_input_data(cfg)
    splits = split_data(
        df,
        cfg["model"]["features"],
        cfg["model"]["target_column"],
        float(cfg["data"]["test_size"]),
        float(cfg["data"]["val_size"]),
        seed,
    )

    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=8,
        min_samples_leaf=3,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(splits.X_train, splits.y_train)

    top_k = int(cfg["explain"]["top_k"])
    preview_rows = int(cfg["explain"].get("preview_rows", 5))
    global_top = top_features_from_global(model, splits.X_val, splits.y_val, top_k)

    sample = splits.X_test.iloc[0]
    local_top = local_explanation_from_importance(model, sample, top_k)
    reliability = explanation_reliability(
        model=model,
        x_row=sample,
        feature_names=cfg["model"]["features"],
        n_bootstrap=int(cfg["explain"]["n_bootstrap"]),
        noise_std=float(cfg["explain"]["noise_std"]),
        top_k=top_k,
    )
    counterfactual = simple_counterfactual(sample, local_top)
    disease_risks = assess_disease_risks(sample)
    test_probs = model.predict_proba(splits.X_test)[:, 1]
    risk_preview = []
    for i in range(min(preview_rows, len(splits.X_test))):
        row = splits.X_test.iloc[i]
        risk_preview.append(
            {
                "patient_row_in_test": int(i),
                "predicted_risk_probability": float(test_probs[i]),
                "predicted_risk_level": "High" if test_probs[i] >= 0.7 else ("Medium" if test_probs[i] >= 0.4 else "Low"),
                "true_target": int(splits.y_test.iloc[i]),
                "disease_risk_assessment": assess_disease_risks(row),
            }
        )

    payload = {
        "global_explanation": global_top,
        "local_explanation": local_top,
        "disease_risk_assessment": disease_risks,
        "patient_risk_preview": risk_preview,
        "reliability": {
            "score": reliability.score,
            "band": reliability.band,
            "topk_overlap": reliability.topk_overlap,
        },
        "counterfactual": counterfactual,
    }

    out_dir = Path(cfg["run"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "explanations.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Wrote explanations to {out_path}")


if __name__ == "__main__":
    main()
