from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve


def safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def gini_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    auc = safe_roc_auc(y_true, y_score)
    if np.isnan(auc):
        return float("nan")
    return float(2.0 * auc - 1.0)


def pr_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def ks_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def binary_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    eps = 1e-7
    p = np.clip(np.asarray(y_score), eps, 1.0 - eps)
    y = np.asarray(y_true).astype(int)
    return {
        "roc_auc": safe_roc_auc(y, p),
        "gini": gini_score(y, p),
        "pr_auc": pr_auc_score(y, p),
        "ks": ks_score(y, p),
        "brier": float(brier_score_loss(y, p)),
        "logloss": float(log_loss(y, p, labels=[0, 1])),
    }


def approval_curve(y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 20) -> list[dict[str, float]]:
    y = np.asarray(y_true)
    s = np.asarray(y_score)
    order = np.argsort(s)
    y_sorted = y[order]
    out = []
    for q in np.linspace(0.05, 1.0, n_bins):
        n = max(1, int(len(y_sorted) * q))
        accepted = y_sorted[:n]
        out.append({"approval_rate": float(q), "bad_rate": float(accepted.mean())})
    return out


def score_quantiles(y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    y = np.asarray(y_true)
    s = np.asarray(y_score)
    edges = np.quantile(s, np.linspace(0.0, 1.0, n_bins + 1))
    out = []
    for i in range(n_bins):
        left, right = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (s >= left) & (s <= right)
        else:
            mask = (s >= left) & (s < right)
        if mask.sum() == 0:
            bad_rate = float("nan")
            score_mean = float("nan")
        else:
            bad_rate = float(y[mask].mean())
            score_mean = float(s[mask].mean())
        out.append({"bin": i, "left": float(left), "right": float(right), "score_mean": score_mean, "bad_rate": bad_rate, "n": int(mask.sum())})
    return out
