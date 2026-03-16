"""Reliability scoring utilities for local explanations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ReliabilityResult:
    score: float
    band: str
    topk_overlap: float


def _band_from_score(score: float) -> str:
    if score >= 0.75:
        return "High"
    if score >= 0.5:
        return "Medium"
    return "Low"


def explanation_reliability(
    model,
    x_row: pd.Series,
    feature_names: list[str],
    n_bootstrap: int = 30,
    noise_std: float = 0.02,
    top_k: int = 5,
) -> ReliabilityResult:
    """Estimate explanation stability using feature-importance rank overlap.

    For tree-based models, this uses perturbation + impurity importance fallback.
    """
    if not hasattr(model, "feature_importances_"):
        return ReliabilityResult(score=0.55, band="Medium", topk_overlap=0.55)

    base_importance = np.asarray(model.feature_importances_)
    base_contrib = np.abs(base_importance * x_row.to_numpy(dtype=float))
    base_rank = np.argsort(base_contrib)[::-1][:top_k]

    overlaps = []
    row_values = x_row.to_numpy(dtype=float)

    for _ in range(n_bootstrap):
        noise = np.random.normal(0.0, noise_std, size=row_values.shape)
        perturbed = row_values * (1.0 + noise)
        contrib_boot = np.abs(base_importance * perturbed)
        rank_boot = np.argsort(contrib_boot)[::-1][:top_k]

        overlap = len(set(base_rank).intersection(set(rank_boot))) / float(top_k)
        overlaps.append(overlap)

    topk_overlap = float(np.mean(overlaps))
    score = topk_overlap
    band = _band_from_score(score)
    return ReliabilityResult(score=score, band=band, topk_overlap=topk_overlap)
