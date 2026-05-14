from __future__ import annotations

from pathlib import Path

import hydra
import lightning.pytorch as pl
import numpy as np
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from scoring.catboost_runner import train_catboost, train_logreg
from scoring.datasets import TabularDataset
from scoring.lightning_modules import TabularLitModule
from scoring.ple import compute_tree_or_quantile_bins, save_bins
from scoring.tabular import build_tabular_torch_model
from scoring.utils import ensure_dir, read_frame, seed_everything


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    seed_everything(int(cfg.seed))
    joined_path = Path(cfg.data.embeddings_dir) / "joined.parquet"
    target_col = str(cfg.data.columns.target)
    split_col = str(cfg.data.columns.split)
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    model_type = model_cfg["type"]
    if model_type == "catboost":
        metrics = train_catboost(joined_path, model_cfg, target_col, split_col, Path(cfg.artifacts_dir) / "models" / "catboost.cbm", Path(cfg.artifacts_dir) / "metrics" / "catboost_valid.json")
        print(metrics)
        return
    if model_type == "logreg":
        metrics = train_logreg(joined_path, model_cfg, target_col, split_col, Path(cfg.artifacts_dir) / "models" / "logreg.joblib", Path(cfg.artifacts_dir) / "metrics" / "logreg_valid.json")
        print(metrics)
        return
    df = read_frame(joined_path)
    feature_cols = [c for c in df.columns if c not in {"client_id", "score_date", target_col, split_col}]
    model_cfg["input_dim"] = len(feature_cols)
    bins = None
    if model_type == "tabm_ple":
        train_df = df[df[split_col] == "train"]
        x_train = train_df[feature_cols].to_numpy(dtype=np.float32)
        y_train = train_df[target_col].to_numpy(dtype=np.float32)
        ple_cfg = model_cfg["ple"]
        bins = compute_tree_or_quantile_bins(
            x_train,
            y_train,
            n_bins=int(ple_cfg.get("n_bins", 48)),
            tree_bins=bool(ple_cfg.get("tree_bins", True)),
            min_samples_leaf=int(ple_cfg.get("min_samples_leaf", 64)),
            min_impurity_decrease=float(ple_cfg.get("min_impurity_decrease", 0.0001)),
        )
        save_bins(bins, Path(cfg.artifacts_dir) / "models" / "tabm_ple_bins.joblib")
    train_ds = TabularDataset(joined_path, target_col=target_col, split_col=split_col, split="train")
    valid_ds = TabularDataset(joined_path, target_col=target_col, split_col=split_col, split="valid")
    train_loader = DataLoader(train_ds, batch_size=int(cfg.train.batch_size), shuffle=True, num_workers=int(cfg.train.num_workers))
    valid_loader = DataLoader(valid_ds, batch_size=int(cfg.train.batch_size), shuffle=False, num_workers=int(cfg.train.num_workers))
    model = build_tabular_torch_model(model_cfg, bins=bins)
    opt_cfg = model_cfg.get("optimizer", {})
    lit = TabularLitModule(
        model,
        lr=float(opt_cfg.get("lr", cfg.train.lr)),
        weight_decay=float(opt_cfg.get("weight_decay", cfg.train.weight_decay)),
        is_tabm=model_type == "tabm_ple",
    )
    ckpt_dir = ensure_dir(Path(cfg.artifacts_dir) / "models")
    callbacks = [
        ModelCheckpoint(dirpath=ckpt_dir, filename=model_type, monitor=str(cfg.train.monitor), mode=str(cfg.train.monitor_mode), save_top_k=1),
        EarlyStopping(monitor=str(cfg.train.monitor), mode=str(cfg.train.monitor_mode), patience=5),
    ]
    trainer = pl.Trainer(
        max_epochs=int(cfg.train.max_epochs),
        accelerator=str(cfg.train.accelerator),
        devices=cfg.train.devices,
        precision=cfg.train.precision,
        gradient_clip_val=float(cfg.train.gradient_clip_val),
        log_every_n_steps=int(cfg.train.log_every_n_steps),
        fast_dev_run=bool(cfg.train.fast_dev_run),
        callbacks=callbacks,
    )
    trainer.fit(lit, train_loader, valid_loader)


if __name__ == "__main__":
    main()
