from __future__ import annotations

from pathlib import Path

import hydra
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from scoring.datasets import SourceSequenceDataset, collate_sequences
from scoring.lightning_modules import ContrastiveLitModule
from scoring.ptls_coles import ContrastiveSequenceEncoder, PTLSAvailableChecker
from scoring.source_model import SourceScoringModel
from scoring.utils import ensure_dir, save_json, seed_everything


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    seed_everything(int(cfg.seed))
    source = str(cfg.model.source)
    ds = SourceSequenceDataset(cfg, source=source, split="train")
    loader = DataLoader(ds, batch_size=int(cfg.train.batch_size), shuffle=True, num_workers=int(cfg.train.num_workers), collate_fn=collate_sequences, drop_last=True)
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    base = SourceScoringModel(
        n_num_features=len(ds.schema.numeric_cols),
        cat_cardinalities=ds.cat_cardinalities,
        sequence_config=model_cfg["encoder"],
        embedding_dim=int(model_cfg["projection_dim"]),
        head_hidden_dim=max(256, int(model_cfg["projection_dim"]) * 2),
        feature_dropout=float(model_cfg["encoder"].get("dropout", 0.1)),
        d_attn=128,
    )
    model = ContrastiveSequenceEncoder(
        base_encoder=base,
        projection_dim=int(model_cfg["projection_dim"]),
        min_crop_len=int(model_cfg.get("min_crop_len", 8)),
        max_crop_ratio=float(model_cfg.get("max_crop_ratio", 0.8)),
    )
    lit = ContrastiveLitModule(model, lr=float(cfg.train.lr), weight_decay=float(cfg.train.weight_decay), temperature=float(model_cfg.get("temperature", 0.1)))
    ckpt_dir = ensure_dir(Path(cfg.artifacts_dir) / "checkpoints" / f"coles_{source}")
    save_json({"ptls_available": PTLSAvailableChecker.available(), "implementation": "ContrastiveSequenceEncoder"}, ckpt_dir / "implementation.json")
    callbacks = [ModelCheckpoint(dirpath=ckpt_dir, filename="last", save_last=True, save_top_k=0)]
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
    trainer.fit(lit, loader)


if __name__ == "__main__":
    main()
