from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, matthews_corrcoef, roc_auc_score


def choose_threshold(y: np.ndarray, probability: np.ndarray) -> float:
    candidates = np.unique(np.r_[0.05, np.linspace(0.05, 0.95, 181), probability])
    scores = [matthews_corrcoef(y, probability >= t) for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = p >= threshold
    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "prevalence": float(y.mean()),
        "auprc": float(average_precision_score(y, p)),
        "auroc": float(roc_auc_score(y, p)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "brier": float(brier_score_loss(y, p)),
        "threshold": float(threshold),
    }


def cluster_bootstrap_delta(y: np.ndarray, base: np.ndarray, candidate: np.ndarray, groups: np.ndarray, iterations: int, seed: int) -> Dict[str, float]:
    unique = np.unique(groups.astype(str))
    indices = {group: np.flatnonzero(groups.astype(str) == group) for group in unique}
    rng, values = np.random.default_rng(seed), []
    for _ in range(int(iterations)):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([indices[group] for group in sampled])
        if np.unique(y[idx]).size < 2:
            continue
        values.append(average_precision_score(y[idx], candidate[idx]) - average_precision_score(y[idx], base[idx]))
    if not values:
        raise RuntimeError("No valid bootstrap replicates")
    delta = average_precision_score(y, candidate) - average_precision_score(y, base)
    return {
        "delta_auprc": float(delta),
        "ci_low": float(np.quantile(values, 0.025)),
        "ci_high": float(np.quantile(values, 0.975)),
        "bootstrap_groups": int(len(unique)),
        "valid_replicates": int(len(values)),
    }
