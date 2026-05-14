from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from torch.utils.data import DataLoader

from scoring.datasets import TabularDataset
from scoring.metrics import approval_curve, binary_metrics, score_quantiles
from scoring.utils import read_frame, save_json, write_frame


def evaluate_predictions(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    metrics = binary_metrics(y_true, y_score)
    metrics["approval_curve"] = approval_curve(y_true, y_score)
    metrics["score_quantiles"] = score_quantiles(y_true, y_score)
    return metrics


def evaluate_catboost(joined_path: str | Path, model_path: str | Path, split: str, target_col: str, split_col: str, predictions_path: str | Path, metrics_path: str | Path) -> dict:
    df = read_frame(joined_path)
    part = df[df[split_col] == split].copy()
    feature_cols = [c for c in part.columns if c not in {"client_id", "score_date", target_col, split_col}]
    model = CatBoostClassifier()
    model.load_model(str(model_path))
    score = model.predict_proba(part[feature_cols])[:, 1]
    pred = part[["client_id", "score_date", target_col, split_col]].copy()
    pred["score"] = score
    metrics = evaluate_predictions(part[target_col].to_numpy(), score)
    write_frame(pred, predictions_path)
    save_json(metrics, metrics_path)
    return metrics


def evaluate_logreg(joined_path: str | Path, model_path: str | Path, split: str, target_col: str, split_col: str, predictions_path: str | Path, metrics_path: str | Path) -> dict:
    df = read_frame(joined_path)
    part = df[df[split_col] == split].copy()
    obj = joblib.load(model_path)
    x = obj["scaler"].transform(part[obj["feature_cols"]])
    score = obj["model"].predict_proba(x)[:, 1]
    pred = part[["client_id", "score_date", target_col, split_col]].copy()
    pred["score"] = score
    metrics = evaluate_predictions(part[target_col].to_numpy(), score)
    write_frame(pred, predictions_path)
    save_json(metrics, metrics_path)
    return metrics
