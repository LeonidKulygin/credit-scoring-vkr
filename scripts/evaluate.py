from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig

from scoring.evaluation import evaluate_catboost, evaluate_logreg
from scoring.metrics import binary_metrics
from scoring.utils import read_frame, save_json, write_frame


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    joined_path = Path(cfg.data.embeddings_dir) / "joined.parquet"
    target_col = str(cfg.data.columns.target)
    split_col = str(cfg.data.columns.split)
    model_type = str(getattr(cfg, "model_type", getattr(cfg, "aggregator", "tabm_ple")))
    split = str(getattr(cfg, "split", "oot"))
    predictions_path = Path(getattr(cfg, "predictions_path", Path(cfg.artifacts_dir) / "predictions" / f"{split}_predictions.parquet"))
    metrics_path = Path(getattr(cfg, "metrics_path", Path(cfg.artifacts_dir) / "metrics" / f"{split}_metrics.json"))
    if model_type == "catboost":
        metrics = evaluate_catboost(joined_path, Path(cfg.artifacts_dir) / "models" / "catboost.cbm", split, target_col, split_col, predictions_path, metrics_path)
        print(metrics)
        return
    if model_type == "logreg":
        metrics = evaluate_logreg(joined_path, Path(cfg.artifacts_dir) / "models" / "logreg.joblib", split, target_col, split_col, predictions_path, metrics_path)
        print(metrics)
        return
    df = read_frame(joined_path)
    part = df[df[split_col] == split].copy()
    if "score" not in part.columns:
        feature_cols = [c for c in part.columns if c not in {"client_id", "score_date", target_col, split_col}]
        score = part[feature_cols].mean(axis=1).rank(pct=True).to_numpy()
    else:
        score = part["score"].to_numpy()
    pred = part[["client_id", "score_date", target_col, split_col]].copy()
    pred["score"] = score
    metrics = binary_metrics(part[target_col].to_numpy(), score)
    write_frame(pred, predictions_path)
    save_json(metrics, metrics_path)
    print(metrics)


if __name__ == "__main__":
    main()
