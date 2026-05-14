from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from scoring.data import SourceSchema, parse_source_schema
from scoring.utils import read_frame


class SourceSequenceDataset(Dataset):
    def __init__(self, cfg: Any, source: str, split: str | None = None):
        self.cfg = cfg
        self.source = source
        self.schema: SourceSchema = parse_source_schema(cfg, source)
        df = read_frame(self.schema.processed_path)
        if split is not None:
            df = df[df[cfg.data.columns.split] == split].copy()
        self.df = df.sort_values([cfg.data.columns.client_id, self.schema.time_col]).reset_index(drop=True)
        self.client_col = cfg.data.columns.client_id
        self.target_col = cfg.data.columns.target
        self.score_date_col = cfg.data.columns.score_date
        self.split_col = cfg.data.columns.split
        self.groups = list(self.df.groupby(self.client_col, sort=False).indices.items())
        self.cat_cardinalities = self._cat_cardinalities()

    def _cat_cardinalities(self) -> list[int]:
        cards = []
        for col in self.schema.categorical_cols:
            cards.append(int(self.df[col].max()) + 1 if len(self.df) else 1)
        return cards

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        client_id, indices = self.groups[idx]
        part = self.df.iloc[indices]
        x_num = part[self.schema.numeric_cols].to_numpy(dtype=np.float32)
        if self.schema.categorical_cols:
            x_cat = part[self.schema.categorical_cols].to_numpy(dtype=np.int64)
        else:
            x_cat = np.zeros((len(part), 0), dtype=np.int64)
        target = float(part[self.target_col].iloc[0])
        score_date = str(part[self.score_date_col].iloc[0])
        return {
            "client_id": int(client_id),
            "score_date": score_date,
            "x_num": torch.from_numpy(x_num),
            "x_cat": torch.from_numpy(x_cat),
            "y": torch.tensor(target, dtype=torch.float32),
            "length": int(len(part)),
        }


def collate_sequences(batch: list[dict[str, Any]]) -> dict[str, Any]:
    batch_size = len(batch)
    max_len = max(item["length"] for item in batch)
    n_num = batch[0]["x_num"].shape[1]
    n_cat = batch[0]["x_cat"].shape[1]
    x_num = torch.zeros(batch_size, max_len, n_num, dtype=torch.float32)
    x_cat = torch.zeros(batch_size, max_len, n_cat, dtype=torch.long)
    mask = torch.ones(batch_size, max_len, dtype=torch.bool)
    y = torch.zeros(batch_size, dtype=torch.float32)
    lengths = torch.zeros(batch_size, dtype=torch.long)
    client_ids = []
    score_dates = []
    for i, item in enumerate(batch):
        length = item["length"]
        x_num[i, :length] = item["x_num"]
        x_cat[i, :length] = item["x_cat"]
        mask[i, :length] = False
        y[i] = item["y"]
        lengths[i] = length
        client_ids.append(item["client_id"])
        score_dates.append(item["score_date"])
    return {
        "x_num": x_num,
        "x_cat": x_cat,
        "key_padding_mask": mask,
        "lengths": lengths,
        "y": y,
        "client_id": client_ids,
        "score_date": score_dates,
    }


class TabularDataset(Dataset):
    def __init__(self, path: str | Path, target_col: str, split_col: str = "split", split: str | None = None):
        df = read_frame(path)
        if split is not None and split_col in df.columns:
            df = df[df[split_col] == split].copy()
        self.meta_cols = [c for c in ["client_id", "score_date", target_col, split_col] if c in df.columns]
        self.feature_cols = [c for c in df.columns if c not in self.meta_cols]
        self.df = df.reset_index(drop=True)
        self.x = self.df[self.feature_cols].to_numpy(dtype=np.float32)
        self.y = self.df[target_col].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "x": torch.from_numpy(self.x[idx]),
            "y": torch.tensor(self.y[idx], dtype=torch.float32),
            "idx": idx,
        }

    def frame_with_predictions(self, scores: np.ndarray) -> pd.DataFrame:
        out = self.df[self.meta_cols].copy()
        out["score"] = scores
        return out
