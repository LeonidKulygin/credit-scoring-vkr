from __future__ import annotations

from pathlib import Path

import hydra
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from scoring.datasets import SourceSequenceDataset, collate_sequences
from scoring.lightning_modules import SourceLitModule
from scoring.source_model import SourceScoringModel
from scoring.utils import ensure_dir, seed_everything


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    seed_everything(int(cfg.seed))
    source = str(cfg.model.source)
    train_ds = SourceSequenceDataset(cfg, source=source, split="train")
    valid_ds = SourceSequenceDataset(cfg, source=source, split="valid")
    train_loader = DataLoader(train_ds, batch_size=int(cfg.train.batch_size), shuffle=True, num_workers=int(cfg.train.num_workers), collate_fn=collate_sequences)
    valid_loader = DataLoader(valid_ds, batch_size=int(cfg.train.batch_size), shuffle=False, num_workers=int(cfg.train.num_workers), collate_fn=collate_sequences)
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    model = SourceScoringModel(
        n_num_features=len(train_ds.schema.numeric_cols),
        cat_cardinalities=train_ds.cat_cardinalities,
        sequence_config=model_cfg["sequence_encoder"],
        embedding_dim=int(model_cfg["head"]["embedding_dim"]),
        head_hidden_dim=int(model_cfg["head"].get("hidden_dim", 256)),
        feature_dropout=float(model_cfg.get("feature_dropout", 0.1)),
        d_attn=int(model_cfg.get("pooling", {}).get("d_attn", 128)),
    )
    lit = SourceLitModule(model, lr=float(cfg.train.lr), weight_decay=float(cfg.train.weight_decay), pos_weight=model_cfg.get("loss", {}).get("pos_weight"))
    ckpt_dir = ensure_dir(Path(cfg.artifacts_dir) / "checkpoints" / f"source_{source}")
    callbacks = [
        ModelCheckpoint(dirpath=ckpt_dir, filename="best", monitor=str(cfg.train.monitor), mode=str(cfg.train.monitor_mode), save_top_k=1),
        EarlyStopping(monitor=str(cfg.train.monitor), mode=str(cfg.train.monitor_mode), patience=3),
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
