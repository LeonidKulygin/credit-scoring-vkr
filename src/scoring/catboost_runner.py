from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scoring.metrics import binary_metrics
from scoring.utils import ensure_dir, read_frame, save_json


def split_xy(df: pd.DataFrame, target_col: str, split_col: str, split: str):
    part = df[df[split_col] == split].copy()
    feature_cols = [c for c in part.columns if c not in {"client_id", "score_date", target_col, split_col}]
    return part[feature_cols], part[target_col].astype(int), feature_cols


def train_catboost(joined_path: str | Path, cfg: dict, target_col: str, split_col: str, model_path: str | Path, metrics_path: str | Path) -> dict:
    df = read_frame(joined_path)
    x_train, y_train, feature_cols = split_xy(df, target_col, split_col, "train")
    x_valid, y_valid, _ = split_xy(df, target_col, split_col, "valid")
    params = {k: v for k, v in cfg.items() if k not in {"kind", "type"}}
    model = CatBoostClassifier(**params)
    model.fit(Pool(x_train, y_train, feature_names=feature_cols), eval_set=Pool(x_valid, y_valid, feature_names=feature_cols), use_best_model=True)
    pred = model.predict_proba(x_valid)[:, 1]
    metrics = binary_metrics(y_valid.to_numpy(), pred)
    ensure_dir(Path(model_path).parent)
    model.save_model(str(model_path))
    save_json(metrics, metrics_path)
    return metrics


def train_logreg(joined_path: str | Path, cfg: dict, target_col: str, split_col: str, model_path: str | Path, metrics_path: str | Path) -> dict:
    df = read_frame(joined_path)
    x_train, y_train, _ = split_xy(df, target_col, split_col, "train")
    x_valid, y_valid, _ = split_xy(df, target_col, split_col, "valid")
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_valid_scaled = scaler.transform(x_valid)
    params = {k: v for k, v in cfg.items() if k not in {"kind", "type"}}
    model = LogisticRegression(**params)
    model.fit(x_train_scaled, y_train)
    pred = model.predict_proba(x_valid_scaled)[:, 1]
    metrics = binary_metrics(y_valid.to_numpy(), pred)
    ensure_dir(Path(model_path).parent)
    joblib.dump({"scaler": scaler, "model": model, "feature_cols": list(x_train.columns)}, model_path)
    save_json(metrics, metrics_path)
    return metrics
