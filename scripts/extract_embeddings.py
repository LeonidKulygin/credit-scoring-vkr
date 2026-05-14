from __future__ import annotations

from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from scoring.datasets import SourceSequenceDataset, collate_sequences
from scoring.source_model import SourceScoringModel
from scoring.utils import ensure_dir, read_frame, seed_everything, write_frame


def build_untrained_extractor(cfg: DictConfig, source: str, ds: SourceSequenceDataset) -> SourceScoringModel:
    source_cfg = cfg.data.sources[source]
    d = int(source_cfg.embedding_dim)
    sequence_cfg = {
        "type": "transformer",
        "d_model": max(64, min(256, d)),
        "num_heads": 8,
        "d_ff": max(256, d * 4),
        "num_layers": 2,
        "dropout": 0.1,
        "max_len": int(source_cfg.max_seq_len) + 2,
    }
    return SourceScoringModel(
        n_num_features=len(ds.schema.numeric_cols),
        cat_cardinalities=ds.cat_cardinalities,
        sequence_config=sequence_cfg,
        embedding_dim=d,
        head_hidden_dim=max(256, d * 2),
        feature_dropout=0.0,
        d_attn=128,
    )


def extract_source(cfg: DictConfig, source: str) -> pd.DataFrame:
    ds = SourceSequenceDataset(cfg, source=source, split=None)
    loader = DataLoader(ds, batch_size=int(cfg.train.batch_size), shuffle=False, num_workers=int(cfg.train.num_workers), collate_fn=collate_sequences)
    model = build_untrained_extractor(cfg, source, ds)
    ckpt_candidates = [
        Path(cfg.artifacts_dir) / "checkpoints" / f"source_{source}" / "best.ckpt",
        Path(cfg.artifacts_dir) / "checkpoints" / f"coles_{source}" / "last.ckpt",
    ]
    for ckpt in ckpt_candidates:
        if ckpt.exists():
            state = torch.load(ckpt, map_location="cpu")
            sd = state.get("state_dict", state)
            clean = {}
            for k, v in sd.items():
                if k.startswith("model.base_encoder."):
                    clean[k.replace("model.base_encoder.", "")] = v
                elif k.startswith("model."):
                    clean[k.replace("model.", "")] = v
            model.load_state_dict(clean, strict=False)
            break
    model.eval()
    rows = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"extract {source}"):
            emb = model.embed(batch).cpu().numpy()
            for i in range(emb.shape[0]):
                row = {"client_id": batch["client_id"][i], "score_date": batch["score_date"][i]}
                for j, val in enumerate(emb[i]):
                    row[f"{source}_emb_{j}"] = float(val)
                rows.append(row)
    out = pd.DataFrame(rows)
    path = Path(cfg.data.embeddings_dir) / f"{source}.parquet"
    write_frame(out, path)
    return out


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    seed_everything(int(cfg.seed))
    sources = list(getattr(cfg, "sources", cfg.data.sources.keys()))
    frames = [extract_source(cfg, str(source)) for source in sources]
    joined = frames[0]
    for frame in frames[1:]:
        joined = joined.merge(frame, on=["client_id", "score_date"], how="outer")
    split_path = Path(cfg.data.splits_dir) / "split.parquet"
    if split_path.exists():
        split = read_frame(split_path)
        split["score_date"] = split["score_date"].astype(str)
        joined["score_date"] = joined["score_date"].astype(str)
        joined = joined.merge(split, on=["client_id", "score_date"], how="left")
    joined = joined.fillna(0.0)
    ensure_dir(cfg.data.embeddings_dir)
    write_frame(joined, Path(cfg.data.embeddings_dir) / "joined.parquet")


if __name__ == "__main__":
    main()
