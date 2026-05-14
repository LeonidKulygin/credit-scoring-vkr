from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig

from scoring.utils import read_frame, write_frame


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    joined_path = Path(cfg.data.embeddings_dir) / "joined.parquet"
    df = read_frame(joined_path)
    target_col = str(cfg.data.columns.target)
    split_col = str(cfg.data.columns.split)
    feature_cols = [c for c in df.columns if c not in {"client_id", "score_date", target_col, split_col}]
    out = df[["client_id", "score_date"]].copy()
    out["score"] = df[feature_cols].mean(axis=1).rank(pct=True)
    write_frame(out, Path(cfg.artifacts_dir) / "predictions" / "predictions.parquet")


if __name__ == "__main__":
    main()
