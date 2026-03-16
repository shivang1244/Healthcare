"""Model training entrypoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.data.dataset import load_input_data, split_data


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_binary(y_true, y_prob) -> dict:
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["run"]["seed"])
    np.random.seed(seed)

    out_dir = Path(cfg["run"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_input_data(cfg)
    splits = split_data(
        df=df,
        features=cfg["model"]["features"],
        target_col=cfg["model"]["target_column"],
        test_size=float(cfg["data"]["test_size"]),
        val_size=float(cfg["data"]["val_size"]),
        seed=seed,
    )

    models = {
        "logreg": LogisticRegression(max_iter=1200, random_state=seed),
        "rf": RandomForestClassifier(
            n_estimators=400,
            max_depth=8,
            min_samples_leaf=3,
            random_state=seed,
            n_jobs=-1,
        ),
    }

    results: dict[str, dict] = {}
    for name, model in models.items():
        model.fit(splits.X_train, splits.y_train)
        val_prob = model.predict_proba(splits.X_val)[:, 1]
        test_prob = model.predict_proba(splits.X_test)[:, 1]

        results[name] = {
            "val": evaluate_binary(splits.y_val, val_prob),
            "test": evaluate_binary(splits.y_test, test_prob),
        }

    best_model_name = max(results.keys(), key=lambda k: results[k]["val"]["auroc"])

    payload = {
        "dataset_mode": str(cfg["data"]["mode"]).lower(),
        "dataset_path": cfg["data"].get("path", ""),
        "n_samples": int(len(df)),
        "best_model": best_model_name,
        "metrics": results,
        "feature_list": cfg["model"]["features"],
    }

    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Wrote metrics to {metrics_path}")


if __name__ == "__main__":
    main()
